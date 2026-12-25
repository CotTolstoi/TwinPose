package org.twinpose.cam;

import android.annotation.SuppressLint;
import android.content.Context;
import android.graphics.Rect;
import android.hardware.camera2.CameraAccessException;
import android.hardware.camera2.CameraCaptureSession;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraConstrainedHighSpeedCaptureSession;
import android.hardware.camera2.CameraDevice;
import android.hardware.camera2.CameraManager;
import android.hardware.camera2.CaptureRequest;
import android.hardware.camera2.CaptureResult;
import android.hardware.camera2.TotalCaptureResult;
import android.hardware.camera2.params.OutputConfiguration;
import android.hardware.camera2.params.SessionConfiguration;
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
import java.util.Iterator;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;

/** One camera -> hardware H.264 encoder -> TCP pipeline with manual exposure and per-frame capture times. */
final class CameraSession {
    private static final int FRAME_MAGIC = 0x31435054; // "TPC1"
    private static final int HEADER_BYTES = 40;

    private static final class Packet {
        final byte[] bytes;
        final boolean key;

        Packet(byte[] bytes, boolean key) {
            this.bytes = bytes;
            this.key = key;
        }
    }

    private final Context context;
    private final CameraManager manager;
    private final OutputStream out;
    private final Runnable onBroken;
    private final String cameraId;
    private final int width;
    private final int height;
    private final int fps;
    private final long periodNs;
    private final int bitrate;
    private final int maxQueuedFrames;
    private final CameraInfo.Mode mode;
    private final BatchClock batchClock; // null when the encoder reports true capture times
    private final CameraCharacteristics characteristics;
    private final boolean bootTimestamps; // SENSOR_TIMESTAMP is CLOCK_BOOTTIME
    private final JSONObject settings = new JSONObject();
    private long exposureNs;
    private int iso;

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
    /** CLOCK_BOOTTIME minus CLOCK_MONOTONIC: the time the phone has slept. It cannot sleep while the camera is open. */
    private final long bootOffsetNs = bootOffset();
    /** Exposure of recent frames by capture time in microseconds. All times in the app are CLOCK_MONOTONIC. */
    private final LongSparseArray<Long> exposures = new LongSparseArray<>();

    CameraSession(Context context, OutputStream out, JSONObject cfg, Runnable onBroken)
            throws CameraAccessException, IOException, JSONException {
        this.context = context;
        this.manager = (CameraManager) context.getSystemService(Context.CAMERA_SERVICE);
        this.out = out;
        this.onBroken = onBroken;
        this.cameraId = cfg.optString("camera_id", "0");
        this.width = cfg.optInt("width", 1280);
        this.height = cfg.optInt("height", 720);
        this.fps = cfg.optInt("fps", 30);
        this.characteristics = manager.getCameraCharacteristics(cameraId);
        this.mode = CameraInfo.mode(characteristics, width, height, fps);
        if (mode == null) {
            throw new IOException("this camera cannot do " + fps + " FPS at " + width + "x" + height);
        }
        Integer source = characteristics.get(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE);
        this.bootTimestamps = source != null
                && source == CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME;
        long wanted = cfg.optLong("sync_period_us") * 1000L;
        this.periodNs = wanted > 0 ? wanted : 1_000_000_000L / mode.sensorFps;
        this.batchClock = mode.keepEvery > 1 ? new BatchClock(mode.batch, periodNs) : null;
        this.bitrate = cfg.optInt("bitrate", 8_000_000);
        this.maxQueuedFrames = Math.max(5, fps / 6);
        applySettings(cfg);
    }

    private synchronized void applySettings(JSONObject cfg) throws JSONException {
        for (Iterator<String> it = cfg.keys(); it.hasNext(); ) {
            String key = it.next();
            if (!key.equals("cmd")) {
                settings.put(key, cfg.get(key));
            }
        }
        exposureNs = clamp(characteristics.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE),
                settings.optLong("exposure_ns", 10_000_000L));
        // A longer exposure would lower the frame rate, and the PC takes such a frame for a phase shift.
        exposureNs = Math.min(exposureNs, periodNs * 96 / 100);
        iso = clamp(characteristics.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE),
                settings.optInt("iso", 1600));
    }

    /** Settings in use, with exposure and ISO as limited by the camera. */
    synchronized JSONObject currentSettings() throws JSONException {
        return new JSONObject(settings.toString()).put("exposure_ns", exposureNs).put("iso", iso);
    }

    private static <T extends Comparable<? super T>> T clamp(Range<T> range, T value) {
        return range == null ? value : range.clamp(value);
    }

    void start() throws Exception {
        cameraThread.start();
        codecThread.start();
        cameraHandler = new Handler(cameraThread.getLooper());
        // Before the encoder starts, because the first call may need an encoder of its own.
        JSONObject capabilities = CameraInfo.describe(context, cameraId);
        startEncoder();
        openCamera();
        float[] focal = characteristics.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS);
        JSONObject hello = new JSONObject()
                .put("protocol", StreamServer.PROTOCOL)
                .put("model", Build.MODEL)
                .put("codec", "h264")
                .put("width", width)
                .put("height", height)
                .put("fps", fps)
                .put("exposure_ns", exposureNs)
                .put("iso", iso)
                .put("focal_length", focal != null && focal.length > 0 ? focal[0] : 0.0)
                .put("capabilities", capabilities);
        out.write((hello + "\n").getBytes(StandardCharsets.UTF_8));
        new Thread(this::sendLoop, "twincam-send").start();
    }

    private void startEncoder() throws IOException {
        MediaFormat f = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, width, height);
        f.setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface);
        f.setInteger(MediaFormat.KEY_BIT_RATE, bitrate * mode.keepEvery);
        f.setInteger(MediaFormat.KEY_BITRATE_MODE, MediaCodecInfo.EncoderCapabilities.BITRATE_MODE_CBR);
        f.setInteger(MediaFormat.KEY_FRAME_RATE, mode.sensorFps);
        f.setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1);
        f.setInteger(MediaFormat.KEY_PRIORITY, 0);
        f.setInteger(MediaFormat.KEY_LATENCY, 1);
        f.setInteger(MediaFormat.KEY_OPERATING_RATE, Math.max(120, mode.sensorFps));
        if (Build.VERSION.SDK_INT >= 29) {
            f.setInteger(MediaFormat.KEY_MAX_B_FRAMES, 0);
        }
        codec = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC);
        if (mode.keepEvery > 1) {
            f.setInteger(CameraInfo.DISPOSABLE_FRAMES, 1);
        }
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
                    createSession(d, new CameraCaptureSession.StateCallback() {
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
                    });
                } catch (CameraAccessException e) {
                    ready.completeExceptionally(e);
                }
            }

            @Override
            public void onDisconnected(CameraDevice d) {
                fail("camera disconnected");
            }

            @Override
            public void onError(CameraDevice d, int error) {
                fail("camera error " + error);
            }

            private void fail(String reason) {
                if (!ready.completeExceptionally(new IOException(reason)) && !ready.isCompletedExceptionally()) {
                    onBroken.run(); // only when already streaming: it closes the connection that carries the reason
                }
            }
        }, cameraHandler);
        try {
            ready.get(6, TimeUnit.SECONDS);
        } catch (TimeoutException e) {
            throw new IOException("camera did not open in 6 s");
        }
    }

    private void createSession(CameraDevice d, CameraCaptureSession.StateCallback cb) throws CameraAccessException {
        if (mode.fast == CameraInfo.FastMode.CONSTRAINED) {
            d.createConstrainedHighSpeedCaptureSession(Collections.singletonList(surface), cb, cameraHandler);
        } else if (mode.fast != CameraInfo.FastMode.NONE && Build.VERSION.SDK_INT >= 28) {
            // The sensor mode is chosen while the session is configured, so it has to know the settings already.
            SessionConfiguration config = new SessionConfiguration(SessionConfiguration.SESSION_REGULAR,
                    Collections.singletonList(new OutputConfiguration(surface)), r -> cameraHandler.post(r), cb);
            config.setSessionParameters(request(periodNs, exposureNs, iso));
            d.createCaptureSession(config);
        } else {
            d.createCaptureSession(Collections.singletonList(surface), cb, cameraHandler);
        }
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
        b.set(CaptureRequest.LENS_FOCUS_DISTANCE, (float) settings.optDouble("focus_distance", 0.3));
        b.set(CaptureRequest.CONTROL_AWB_MODE,
                settings.optInt("white_balance", CaptureRequest.CONTROL_AWB_MODE_AUTO));
        b.set(CaptureRequest.CONTROL_AWB_LOCK, settings.optInt("white_balance_lock") != 0);
        b.set(CaptureRequest.FLASH_MODE, settings.optInt("torch") != 0
                ? CaptureRequest.FLASH_MODE_TORCH : CaptureRequest.FLASH_MODE_OFF);
        b.set(CaptureRequest.SCALER_CROP_REGION, cropRegion());
        // Stabilisation would shift the picture against the calibration.
        b.set(CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE, CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE_OFF);
        b.set(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE, CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE_OFF);
        b.set(CaptureRequest.NOISE_REDUCTION_MODE,
                settings.optInt("noise_reduction", CaptureRequest.NOISE_REDUCTION_MODE_FAST));
        b.set(CaptureRequest.EDGE_MODE, settings.optInt("sharpening", CaptureRequest.EDGE_MODE_FAST));
        if (mode.fast != CameraInfo.FastMode.NONE) {
            b.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, new Range<>(mode.sensorFps, mode.sensorFps));
        }
        if (mode.fast == CameraInfo.FastMode.MEDIATEK && Build.VERSION.SDK_INT >= 29) {
            b.set(new CaptureRequest.Key<>("com.mediatek.smvrfeature.smvrMode", int[].class),
                    new int[] {mode.sensorFps, mode.batch});
        }
        return b.build();
    }

    /** Digital zoom. Most phones only crop around the centre and ignore the pan. */
    private Rect cropRegion() {
        Rect full = characteristics.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE);
        Float max = characteristics.get(CameraCharacteristics.SCALER_AVAILABLE_MAX_DIGITAL_ZOOM);
        double zoom = Math.max(1.0, Math.min(settings.optDouble("zoom", 1.0), max == null ? 1.0 : max));
        int w = (int) (full.width() / zoom);
        int h = (int) (full.height() / zoom);
        double panX = Math.max(-1.0, Math.min(1.0, settings.optDouble("pan_x", 0.0)));
        double panY = Math.max(-1.0, Math.min(1.0, settings.optDouble("pan_y", 0.0)));
        int left = (int) ((full.width() - w) * (panX + 1.0) / 2.0);
        int top = (int) ((full.height() - h) * (panY + 1.0) / 2.0);
        return new Rect(left, top, left + w, top + h);
    }

    private void repeat() throws CameraAccessException {
        CaptureRequest r = request(periodNs, exposureNs, iso);
        if (mode.fast == CameraInfo.FastMode.CONSTRAINED) {
            session.setRepeatingBurst(((CameraConstrainedHighSpeedCaptureSession) session).createHighSpeedRequestList(r),
                    resultListener, cameraHandler);
        } else {
            session.setRepeatingRequest(r, resultListener, cameraHandler);
        }
    }

    private final CameraCaptureSession.CaptureCallback resultListener = new CameraCaptureSession.CaptureCallback() {
        @Override
        public void onCaptureCompleted(CameraCaptureSession s, CaptureRequest r, TotalCaptureResult result) {
            Long skew = result.get(CaptureResult.SENSOR_ROLLING_SHUTTER_SKEW);
            Long exposure = result.get(CaptureResult.SENSOR_EXPOSURE_TIME);
            Long timestamp = result.get(CaptureResult.SENSOR_TIMESTAMP);
            rollingShutterNs = skew == null ? 0 : skew;
            if (timestamp == null) {
                return;
            }
            long now = System.nanoTime();
            long captured = sensorTime(timestamp, now);
            if (batchClock != null) {
                batchClock.onBatch(captured, now);
            }
            if (exposure != null) {
                synchronized (exposures) {
                    exposures.put(captured / 1000L, exposure);
                    while (exposures.size() > 128) {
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
                        if (cmd.has("bitrate")) {
                            Bundle b = new Bundle();
                            b.putInt(MediaCodec.PARAMETER_KEY_VIDEO_BITRATE, cmd.optInt("bitrate") * mode.keepEvery);
                            codec.setParameters(b);
                        }
                        repeat();
                        break;
                    case "shift":
                        if (mode.fast != CameraInfo.FastMode.NONE) {
                            break; // frames are close enough together without phase control
                        }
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
            } catch (CameraAccessException | JSONException | IllegalStateException e) {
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
        long captured = batchClock != null
                ? batchClock.next(now, key) : toMonotonic(info.presentationTimeUs * 1000L, now);
        if (batchClock != null && (captured == 0 || !key && isDisposable(data))) {
            return;
        }
        ByteBuffer b = ByteBuffer.allocate(HEADER_BYTES + size).order(ByteOrder.LITTLE_ENDIAN);
        b.putInt(FRAME_MAGIC);
        b.put((byte) (key ? 1 : 0));
        b.put((byte) 0);
        b.putShort((short) 0);
        b.putInt(seq++);
        b.putInt(size);
        long exposure = exposureOf(captured / 1000L);
        b.putLong(captured + exposure / 2);
        b.putLong(now);
        b.putInt((int) (exposure / 1000));
        b.putInt((int) (rollingShutterNs / 1000));
        b.put(prefix);
        b.put(data);

        synchronized (queue) {
            if (queue.size() >= maxQueuedFrames) {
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

    /** True for an H.264 picture that no other picture refers to (nal_ref_idc is 0). Leaves the buffer untouched. */
    private static boolean isDisposable(ByteBuffer data) {
        for (int i = data.position(); i + 3 < data.limit(); i++) {
            if (data.get(i) == 0 && data.get(i + 1) == 0 && data.get(i + 2) == 1) {
                int header = data.get(i + 3);
                int type = header & 0x1f;
                if (type == 1 || type == 5) {
                    return (header >> 5 & 3) == 0;
                }
            }
        }
        return false;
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

    private static long bootOffset() {
        long offset = 0;
        long shortest = Long.MAX_VALUE;
        for (int i = 0; i < 5; i++) { // another thread may run between two calls; the fastest try is the best one
            long before = System.nanoTime();
            long boot = SystemClock.elapsedRealtimeNanos();
            long took = System.nanoTime() - before;
            if (took < shortest) {
                shortest = took;
                offset = boot - before - took / 2;
            }
        }
        return offset;
    }

    /** Converts SENSOR_TIMESTAMP. Android does the same for the frames it gives to an encoder. */
    private long sensorTime(long timestampNs, long nowMonotonicNs) {
        return bootTimestamps ? timestampNs - bootOffsetNs : toMonotonic(timestampNs, nowMonotonicNs);
    }

    /** For times of an undeclared clock, CLOCK_MONOTONIC or CLOCK_BOOTTIME depending on the phone: the plausible one. */
    private long toMonotonic(long timestampNs, long nowMonotonicNs) {
        long ageMonotonic = nowMonotonicNs - timestampNs;
        long ageBoot = ageMonotonic + bootOffsetNs;
        boolean monotonicOk = ageMonotonic >= 0 && ageMonotonic < 2_000_000_000L;
        boolean bootOk = ageBoot >= 0 && ageBoot < 2_000_000_000L;
        return !monotonicOk && bootOk ? timestampNs - bootOffsetNs : timestampNs;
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
