package org.twinpose.cam;

import android.content.Context;
import android.graphics.SurfaceTexture;
import android.hardware.camera2.CameraAccessException;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraManager;
import android.hardware.camera2.params.StreamConfigurationMap;
import android.media.MediaCodec;
import android.media.MediaFormat;
import android.os.Build;
import android.util.Range;
import android.util.Size;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.io.IOException;
import java.util.Arrays;

/** What a camera can do: the settings offered to the PC and the way each frame rate is reached. */
final class CameraInfo {
    /** Makes every second frame unused by later ones, so that it can be left out. The encoder then invents timestamps. */
    static final String DISPOSABLE_FRAMES = "vendor.mtk.ext.venc.smvr.feature-on";
    private static final int NORMAL_FPS = 30;
    /** 240 FPS is listed by a phone whose sensor only does 120, and asking for it crashes the camera service. */
    private static final int MEDIATEK_MAX_FPS = 120;
    private static final int[] FRAME_RATES = {30, 60, 120, 240};
    /** 4:3 sizes show the whole sensor; 16:9 cuts a quarter of the height off. */
    private static final int[][] SIZES = {
            {1920, 1080}, {1440, 1080}, {1280, 960}, {1280, 720}, {960, 540}, {640, 480}};

    /** Phones differ in which of these they support for rates above 30 FPS. */
    enum FastMode { NONE, FPS_RANGE, CONSTRAINED, MEDIATEK }

    /** How to run the sensor for a requested output rate. */
    static final class Mode {
        final FastMode fast;
        final int sensorFps;
        final int batch; // MediaTek: frames delivered together
        final int keepEvery; // 2 = the encoder's disposable frames are not sent

        Mode(FastMode fast, int sensorFps, int batch, int keepEvery) {
            this.fast = fast;
            this.sensorFps = sensorFps;
            this.batch = batch;
            this.keepEvery = keepEvery;
        }
    }

    private static Boolean skipsFrames;

    private CameraInfo() {
    }

    /** Returns null when the camera has no way to reach this rate at this size. */
    static Mode mode(CameraCharacteristics ch, int width, int height, int fps) {
        if (fps <= NORMAL_FPS) {
            return new Mode(FastMode.NONE, fps, 1, 1);
        }
        int batch = mediatekBatch(ch, width, height, fps);
        if (batch > 0) {
            return new Mode(FastMode.MEDIATEK, fps, batch, 1);
        }
        Range<Integer> wanted = new Range<>(fps, fps);
        Range<Integer>[] ranges = ch.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES);
        if (ranges != null && Arrays.asList(ranges).contains(wanted)) {
            return new Mode(FastMode.FPS_RANGE, fps, 1, 1);
        }
        if (constrained(ch, new Size(width, height), wanted)) {
            return new Mode(FastMode.CONSTRAINED, fps, 1, 1);
        }
        batch = mediatekBatch(ch, width, height, fps * 2);
        return batch > 0 && encoderSkipsFrames() ? new Mode(FastMode.MEDIATEK, fps * 2, batch, 2) : null;
    }

    /** Asked once: it takes an encoder instance to find out. */
    private static synchronized boolean encoderSkipsFrames() {
        if (skipsFrames == null) {
            if (Build.VERSION.SDK_INT < 31) {
                return false;
            }
            try {
                MediaCodec codec = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC);
                try {
                    skipsFrames = codec.getSupportedVendorParameters().contains(DISPOSABLE_FRAMES);
                } finally {
                    codec.release();
                }
            } catch (IOException e) {
                return false;
            }
        }
        return skipsFrames;
    }

    private static boolean constrained(CameraCharacteristics ch, Size size, Range<Integer> wanted) {
        int[] capabilities = ch.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES);
        StreamConfigurationMap map = ch.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP);
        return map != null
                && contains(capabilities,
                        CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_CONSTRAINED_HIGH_SPEED_VIDEO)
                && Arrays.asList(map.getHighSpeedVideoSizes()).contains(size)
                && Arrays.asList(map.getHighSpeedVideoFpsRangesFor(size)).contains(wanted);
    }

    /**
     * MediaTek phones may list a slow-motion mode without declaring the high-speed capability, and Android then
     * rejects the standard session. The vendor parameter switches the sensor in an ordinary session instead.
     * Only listed modes are used: others (such as smaller batches) crash the camera service.
     */
    private static int mediatekBatch(CameraCharacteristics ch, int width, int height, int fps) {
        if (Build.VERSION.SDK_INT < 29 || fps > MEDIATEK_MAX_FPS) {
            return 0;
        }
        try {
            int[] modes = ch.get(new CameraCharacteristics.Key<>(
                    "com.mediatek.smvrfeature.availableSmvrModes", int[].class));
            for (int i = 0; modes != null && i + 3 < modes.length; i += 4) {
                if (modes[i] == width && modes[i + 1] == height && modes[i + 2] == fps) {
                    return modes[i + 3];
                }
            }
        } catch (IllegalArgumentException e) {
            // Not a MediaTek camera.
        }
        return 0;
    }

    static JSONObject describe(Context context, String cameraId) throws CameraAccessException, JSONException {
        CameraManager manager = (CameraManager) context.getSystemService(Context.CAMERA_SERVICE);
        CameraCharacteristics ch = manager.getCameraCharacteristics(cameraId);
        JSONArray cameras = new JSONArray();
        for (String id : manager.getCameraIdList()) {
            CameraCharacteristics c = manager.getCameraCharacteristics(id);
            Integer facing = c.get(CameraCharacteristics.LENS_FACING);
            float[] focal = c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS);
            cameras.put(new JSONObject()
                    .put("id", id)
                    .put("facing", facing != null && facing == CameraCharacteristics.LENS_FACING_FRONT ? "front" : "back")
                    .put("focal_length", focal != null && focal.length > 0 ? focal[0] : 0.0));
        }

        JSONArray sizes = new JSONArray();
        StreamConfigurationMap map = ch.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP);
        Size[] supported = map == null ? null : map.getOutputSizes(SurfaceTexture.class);
        for (int[] s : SIZES) {
            if (supported == null || !Arrays.asList(supported).contains(new Size(s[0], s[1]))) {
                continue;
            }
            JSONArray rates = new JSONArray();
            for (int fps : FRAME_RATES) {
                if (mode(ch, s[0], s[1], fps) != null) {
                    rates.put(fps);
                }
            }
            sizes.put(new JSONObject().put("width", s[0]).put("height", s[1]).put("fps", rates));
        }

        Float focusMax = ch.get(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE);
        Float zoomMax = ch.get(CameraCharacteristics.SCALER_AVAILABLE_MAX_DIGITAL_ZOOM);
        Integer cropping = ch.get(CameraCharacteristics.SCALER_CROPPING_TYPE);
        Boolean torch = ch.get(CameraCharacteristics.FLASH_INFO_AVAILABLE);
        return new JSONObject()
                .put("cameras", cameras)
                .put("sizes", sizes)
                .put("exposure_ns", range(ch.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE)))
                .put("iso", range(ch.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE)))
                .put("focus_max", focusMax == null ? 0.0 : focusMax)
                .put("zoom_max", zoomMax == null ? 1.0 : zoomMax)
                .put("pan", cropping != null && cropping == CameraCharacteristics.SCALER_CROPPING_TYPE_FREEFORM)
                .put("white_balance", list(ch.get(CameraCharacteristics.CONTROL_AWB_AVAILABLE_MODES)))
                .put("noise_reduction",
                        list(ch.get(CameraCharacteristics.NOISE_REDUCTION_AVAILABLE_NOISE_REDUCTION_MODES)))
                .put("sharpening", list(ch.get(CameraCharacteristics.EDGE_AVAILABLE_EDGE_MODES)))
                .put("torch", torch != null && torch);
    }

    static boolean contains(int[] values, int wanted) {
        for (int i = 0; values != null && i < values.length; i++) {
            if (values[i] == wanted) {
                return true;
            }
        }
        return false;
    }

    private static JSONArray list(int[] values) {
        JSONArray a = new JSONArray();
        for (int i = 0; values != null && i < values.length; i++) {
            a.put(values[i]);
        }
        return a;
    }

    private static JSONArray range(Range<? extends Number> r) {
        return r == null ? new JSONArray() : new JSONArray().put(r.getLower()).put(r.getUpper());
    }
}
