package org.twinpose.cam;

import android.annotation.SuppressLint;
import android.content.Context;
import android.hardware.camera2.CameraAccessException;
import android.hardware.camera2.CameraCaptureSession;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraDevice;
import android.hardware.camera2.CameraManager;
import android.hardware.camera2.CaptureRequest;
import android.hardware.camera2.CaptureResult;
import android.hardware.camera2.TotalCaptureResult;
import android.media.MediaCodec;
import android.media.MediaCodecInfo;
import android.media.MediaFormat;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.SystemClock;
import android.util.Log;
import android.util.Range;
import android.util.LongSparseArray;
import android.view.Surface;

import org.json.JSONException;
import org.json.JSONObject;

import java.io.IOException;
import java.io.OutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.ArrayDeque;
import java.util.Collections;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;

/** One camera -> hardware H.264 encoder -> TCP pipeline with manual exposure and per-frame capture times. */
final class CameraSession {
    private static final int FRAME_MAGIC = 0x31435054; // "TPC1"
    private static final int HEADER_BYTES = 40;
    private static final int MAX_QUEUED_FRAMES = 5;

    private static final class Packet {
        final byte[] bytes;
        final boolean key;

        Packet(byte[] bytes, boolean key) {
            this.bytes = bytes;
            this.key = key;
        }
    }

    private final CameraManager manager;
    private final OutputStream out;
    private final Runnable onBroken;
    private final String cameraId;
    private final int width;
    private final int height;
    private final int fps;
    private final long periodNs;
    private final int bitrate;
    private long exposureNs;
    private int iso;
    private float focusDiopters;

    private final HandlerThread cameraThread = new HandlerThread("twincam-camera");
    private final HandlerThread codecThread = new HandlerThread("twincam-codec");
    private Handler cameraHandler;
    private CameraDevice device;
    private CameraCaptureSession session;
    private MediaCodec codec;
    private Surface surface;
    private byte[] codecConfig = new byte[0];

    private final ArrayDeque<Packet> queue = new ArrayDeque<>();
    private boolean waitForKey = true;
    private int seq;
    private int dropped;
    private volatile boolean closed;
    private volatile long rollingShutterNs;
    /** Exposure of recent frames by sensor timestamp in microseconds, the key the encoder reports back. */
    private final LongSparseArray<Long> exposures = new LongSparseArray<>();

    CameraSession(Context context, OutputStream out, JSONObject cfg, Runnable onBroken) throws CameraAccessException {
        this.manager = (CameraManager) context.getSystemService(Context.CAMERA_SERVICE);
        this.out = out;
        this.onBroken = onBroken;
        this.cameraId = cfg.optString("camera_id", "0");
        this.width = cfg.optInt("width", 1280);
        this.height = cfg.optInt("height", 720);
        this.fps = cfg.optInt("fps", 30);
        long wanted = cfg.optLong("sync_period_us") * 1000L;
        this.periodNs = wanted > 0 ? wanted : 1_000_000_000L / fps;
        this.bitrate = cfg.optInt("bitrate", 8_000_000);
        applySettings(cfg);
    }

    private void applySettings(JSONObject cfg) throws CameraAccessException {
        CameraCharacteristics ch = manager.getCameraCharacteristics(cameraId);
        exposureNs = clamp(ch.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE),
                cfg.optLong("exposure_ns", exposureNs > 0 ? exposureNs : 10_000_000L));
        iso = clamp(ch.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE), cfg.optInt("iso", iso > 0 ? iso : 1600));
        focusDiopters = (float) cfg.optDouble("focus_distance", focusDiopters);
    }

    private static <T extends Comparable<? super T>> T clamp(Range<T> range, T value) {
        return range == null ? value : range.clamp(value);
    }

    void start() throws Exception {
        cameraThread.start();
        codecThread.start();
        cameraHandler = new Handler(cameraThread.getLooper());
        startEncoder();
        openCamera();
        CameraCharacteristics ch = manager.getCameraCharacteristics(cameraId);
        float[] focal = ch.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS);
        JSONObject hello = new JSONObject()
                .put("model", Build.MODEL)
                .put("codec", "h264")
                .put("width", width)
                .put("height", height)
                .put("fps", fps)
                .put("exposure_ns", exposureNs)
                .put("iso", iso)
                .put("focal_length", focal != null && focal.length > 0 ? focal[0] : 0.0);
        out.write((hello + "\n").getBytes(StandardCharsets.UTF_8));
        new Thread(this::sendLoop, "twincam-send").start();
    }

    private void startEncoder() throws IOException {
        MediaFormat f = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, width, height);
        f.setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface);
        f.setInteger(MediaFormat.KEY_BIT_RATE, bitrate);
        f.setInteger(MediaFormat.KEY_BITRATE_MODE, MediaCodecInfo.EncoderCapabilities.BITRATE_MODE_CBR);
        f.setInteger(MediaFormat.KEY_FRAME_RATE, fps);
        f.setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1);
        f.setInteger(MediaFormat.KEY_PRIORITY, 0);
        f.setInteger(MediaFormat.KEY_LATENCY, 1);
        f.setInteger(MediaFormat.KEY_OPERATING_RATE, 120);
        if (Build.VERSION.SDK_INT >= 29) {
            f.setInteger(MediaFormat.KEY_MAX_B_FRAMES, 0);
        }
        codec = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC);
        codec.setCallback(new EncoderCallback(), new Handler(codecThread.getLooper()));
        codec.configure(f, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE);
        surface = codec.createInputSurface();
        codec.start();
    }

    @SuppressLint("MissingPermission") // MainActivity starts the server only after the permission is granted.
    private void openCamera() throws Exception {
        CompletableFuture<Void> ready = new CompletableFuture<>();
        manager.openCamera(cameraId, new CameraDevice.StateCallback() {
            @Override
            public void onOpened(CameraDevice d) {
                device = d;
                try {
                    d.createCaptureSession(Collections.singletonList(surface), new CameraCaptureSession.StateCallback() {
                        @Override
                        public void onConfigured(CameraCaptureSession s) {
                            session = s;
                            try {
                                repeat();
                                ready.complete(null);
                            } catch (Exception e) {
                                ready.completeExceptionally(e);
                            }
                        }

                        @Override
                        public void onConfigureFailed(CameraCaptureSession s) {
                            ready.completeExceptionally(new IOException("camera session was rejected"));
                        }
                    }, cameraHandler);
                } catch (CameraAccessException e) {
                    ready.completeExceptionally(e);
                }
            }

            @Override
            public void onDisconnected(CameraDevice d) {
                ready.completeExceptionally(new IOException("camera disconnected"));
                onBroken.run();
            }

            @Override
            public void onError(CameraDevice d, int error) {
                ready.completeExceptionally(new IOException("camera error " + error));
                onBroken.run();
            }
        }, cameraHandler);
        ready.get(6, TimeUnit.SECONDS);
    }

    private CaptureRequest request(long frameDurationNs, long exposure, int sensitivity) throws CameraAccessException {
        CaptureRequest.Builder b = device.createCaptureRequest(CameraDevice.TEMPLATE_RECORD);
        b.addTarget(surface);
        b.set(CaptureRequest.CONTROL_MODE, CaptureRequest.CONTROL_MODE_AUTO);
        b.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF);
        b.set(CaptureRequest.SENSOR_EXPOSURE_TIME, exposure);
        b.set(CaptureRequest.SENSOR_SENSITIVITY, sensitivity);
        b.set(CaptureRequest.SENSOR_FRAME_DURATION, frameDurationNs);
        b.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_OFF);
        b.set(CaptureRequest.LENS_FOCUS_DISTANCE, focusDiopters);
        b.set(CaptureRequest.CONTROL_AWB_MODE, CaptureRequest.CONTROL_AWB_MODE_AUTO);
        // Stabilisation would shift the picture against the calibration.
        b.set(CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE, CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE_OFF);
        b.set(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE, CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE_OFF);
        b.set(CaptureRequest.NOISE_REDUCTION_MODE, CaptureRequest.NOISE_REDUCTION_MODE_FAST);
        b.set(CaptureRequest.EDGE_MODE, CaptureRequest.EDGE_MODE_FAST);
        return b.build();
    }

    private void repeat() throws CameraAccessException {
        session.setRepeatingRequest(request(periodNs, exposureNs, iso), resultListener, cameraHandler);
    }

    private final CameraCaptureSession.CaptureCallback resultListener = new CameraCaptureSession.CaptureCallback() {
        @Override
        public void onCaptureCompleted(CameraCaptureSession s, CaptureRequest r, TotalCaptureResult result) {
            Long skew = result.get(CaptureResult.SENSOR_ROLLING_SHUTTER_SKEW);
            Long exposure = result.get(CaptureResult.SENSOR_EXPOSURE_TIME);
            Long timestamp = result.get(CaptureResult.SENSOR_TIMESTAMP);
            rollingShutterNs = skew == null ? 0 : skew;
            if (timestamp != null && exposure != null) {
                synchronized (exposures) {
                    exposures.put(timestamp / 1000L, exposure);
                    while (exposures.size() > 32) {
                        exposures.removeAt(0);
                    }
                }
            }
        }
    };

    /**
     * Runs a command from the PC: "set" changes exposure/ISO/focus, "key" asks for an I-frame and "shift" delays all
     * later frames. Some phones ignore SENSOR_FRAME_DURATION, but none can end a frame before its exposure does, so
     * the delay comes from one frame exposed for longer than the frame period (the PC drops that frame).
     */
    void command(JSONObject cmd) throws JSONException {
        cameraHandler.post(() -> {
            try {
                if (closed || session == null) {
                    return;
                }
                switch (cmd.optString("cmd")) {
                    case "set":
                        applySettings(cmd);
                        repeat();
                        break;
                    case "shift":
                        long nativePeriod = cmd.optLong("period_ns", periodNs);
                        long exposure = nativePeriod + Math.max(0, Math.min(nativePeriod, cmd.optLong("ns")));
                        int sensitivity = (int) Math.max(100, iso * exposureNs / exposure);
                        session.capture(request(exposure, exposure, sensitivity), resultListener, cameraHandler);
                        break;
                    case "key":
                        requestKeyFrame();
                        break;
                    default:
                        Log.w(StreamServer.TAG, "unknown command " + cmd);
                }
            } catch (CameraAccessException | IllegalStateException e) {
                Log.w(StreamServer.TAG, "command failed", e);
            }
        });
    }

    private void requestKeyFrame() {
        Bundle b = new Bundle();
        b.putInt(MediaCodec.PARAMETER_KEY_REQUEST_SYNC_FRAME, 0);
        codec.setParameters(b);
    }

    private final class EncoderCallback extends MediaCodec.Callback {
        @Override
        public void onInputBufferAvailable(MediaCodec c, int index) {
            // Input comes from the camera surface.
        }

        @Override
        public void onOutputBufferAvailable(MediaCodec c, int index, MediaCodec.BufferInfo info) {
            try {
                ByteBuffer data = c.getOutputBuffer(index);
                if (data != null && info.size > 0) {
                    data.position(info.offset).limit(info.offset + info.size);
                    onEncoded(data, info);
                }
                c.releaseOutputBuffer(index, false);
            } catch (IllegalStateException e) {
                if (!closed) {
                    Log.w(StreamServer.TAG, "encoder output failed", e);
                }
            }
        }

        @Override
        public void onError(MediaCodec c, MediaCodec.CodecException e) {
            Log.e(StreamServer.TAG, "encoder error", e);
            onBroken.run();
        }

        @Override
        public void onOutputFormatChanged(MediaCodec c, MediaFormat format) {
            Log.i(StreamServer.TAG, "encoder format " + format);
        }
    }

    private void onEncoded(ByteBuffer data, MediaCodec.BufferInfo info) {
        if ((info.flags & MediaCodec.BUFFER_FLAG_CODEC_CONFIG) != 0) {
            codecConfig = new byte[info.size];
            data.get(codecConfig);
            return;
        }
        boolean key = (info.flags & MediaCodec.BUFFER_FLAG_KEY_FRAME) != 0;
        byte[] prefix = key ? codecConfig : new byte[0];
        int size = prefix.length + info.size;
        long now = System.nanoTime();
        ByteBuffer b = ByteBuffer.allocate(HEADER_BYTES + size).order(ByteOrder.LITTLE_ENDIAN);
        b.putInt(FRAME_MAGIC);
        b.put((byte) (key ? 1 : 0));
        b.put((byte) 0);
        b.putShort((short) 0);
        b.putInt(seq++);
        b.putInt(size);
        long exposure = exposureOf(info.presentationTimeUs);
        b.putLong(toMonotonic(info.presentationTimeUs * 1000L, now) + exposure / 2);
        b.putLong(now);
        b.putInt((int) (exposure / 1000));
        b.putInt((int) (rollingShutterNs / 1000));
        b.put(prefix);
        b.put(data);

        synchronized (queue) {
            if (queue.size() >= MAX_QUEUED_FRAMES) {
                // Wi-Fi stalled: old frames are useless, restart from a fresh key frame.
                dropped += queue.size();
                queue.clear();
                waitForKey = true;
                requestKeyFrame();
            }
            if (waitForKey && !key) {
                dropped++;
                return;
            }
            waitForKey = false;
            queue.add(new Packet(b.array(), key));
            queue.notifyAll();
        }
    }

    private long exposureOf(long timestampUs) {
        synchronized (exposures) {
            for (int i = exposures.size() - 1; i >= 0; i--) {
                if (Math.abs(exposures.keyAt(i) - timestampUs) <= 1000) {
                    return exposures.valueAt(i);
                }
            }
        }
        return exposureNs;
    }

    /** Camera timestamps use either CLOCK_MONOTONIC or CLOCK_BOOTTIME depending on the phone; pick the plausible one. */
    private static long toMonotonic(long timestampNs, long nowMonotonicNs) {
        long bootOffset = SystemClock.elapsedRealtimeNanos() - System.nanoTime();
        long ageMonotonic = nowMonotonicNs - timestampNs;
        long ageBoot = ageMonotonic + bootOffset;
        boolean monotonicOk = ageMonotonic >= 0 && ageMonotonic < 2_000_000_000L;
        boolean bootOk = ageBoot >= 0 && ageBoot < 2_000_000_000L;
        return !monotonicOk && bootOk ? timestampNs - bootOffset : timestampNs;
    }

    private void sendLoop() {
        try {
            while (!closed) {
                Packet p;
                synchronized (queue) {
                    while (queue.isEmpty() && !closed) {
                        queue.wait(500);
                    }
                    p = queue.poll();
                }
                if (p != null) {
                    out.write(p.bytes);
                }
            }
        } catch (IOException | InterruptedException e) {
            if (!closed) {
                onBroken.run();
            }
        }
    }

    void close() {
        closed = true;
        synchronized (queue) {
            queue.notifyAll();
        }
        if (device != null) {
            device.close();
        }
        if (codec != null) {
            try {
                codec.stop();
            } catch (IllegalStateException ignored) {
                // The encoder already failed.
            }
            codec.release();
        }
        if (surface != null) {
            surface.release();
        }
        cameraThread.quitSafely();
        codecThread.quitSafely();
        Log.i(StreamServer.TAG, "session closed, frames " + seq + ", dropped " + dropped);
    }
}
