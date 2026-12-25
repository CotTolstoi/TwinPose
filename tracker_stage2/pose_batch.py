"""Batched RTMPose inference with sub-bin SimCC decoding and optional test-time augmentation.

rtmlib decodes SimCC with a plain argmax, so joints snap to a grid of roughly 1.5-2 image pixels, and it runs one
crop per session call. Here every crop of every camera goes through the network in a single batch, peaks are refined
with a parabola, and (optionally) a mirrored copy and a tighter crop are averaged in.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

POSE_TTA_MODES: tuple[str, ...] = ("off", "flip", "full")

# Halpe-26 index of the mirrored joint.
HALPE26_FLIP: tuple[int, ...] = (
    0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15,
    17, 18, 19,
    21, 20, 23, 22, 25, 24,
)

_BBOX_PADDING = 1.25  # same crop padding as rtmlib
_TIGHT_CROP_EXTENT = 1.35  # second-scale crop size relative to the unpadded skeleton box
_SIMCC_SPLIT = 2.0


def refine_simcc_peak(simcc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return parabola-refined peak positions (in bins) and peak values along the last axis."""
    idx = np.argmax(simcc, axis=-1)
    peak = np.take_along_axis(simcc, idx[..., None], axis=-1)[..., 0]
    mid = np.clip(idx, 1, simcc.shape[-1] - 2)
    left, centre, right = (
        np.take_along_axis(simcc, (mid + k)[..., None], axis=-1)[..., 0].astype(np.float64) for k in (-1, 0, 1)
    )
    curvature = left - 2.0 * centre + right
    usable = curvature < -1e-9
    offset = np.where(usable, 0.5 * (left - right) / np.where(usable, curvature, 1.0), 0.0)
    # On the array border the peak has no two neighbours, so the plain argmax is kept.
    return np.where(mid == idx, mid + np.clip(offset, -0.5, 0.5), idx), peak


class BatchedRTMPose:
    """Runs one RTMPose ONNX session on many (image, bbox) items at once."""

    def __init__(
        self,
        session: object,
        input_size: tuple[int, int],
        mean: Sequence[float],
        std: Sequence[float],
        tta: str = "full",
        roi_pad: float = 0.30,
    ) -> None:
        if tta not in POSE_TTA_MODES:
            raise ValueError(f"Unsupported pose TTA mode {tta!r}; expected one of {POSE_TTA_MODES}")
        self._session = session
        self._input_name = session.get_inputs()[0].name
        self._w, self._h = int(input_size[0]), int(input_size[1])
        levels = np.arange(256, dtype=np.float32)
        inv_std = 1.0 / np.asarray(std, dtype=np.float32)
        self._normalized = [(levels - m) * k for m, k in zip(np.asarray(mean, dtype=np.float32), inv_std)]
        self._batch = np.empty((0, 3, self._h, self._w), dtype=np.float32)
        self.tta = tta
        self._scales: tuple[float, ...] = (1.0,)
        if tta == "full":
            self._scales = (1.0, float(np.clip(_TIGHT_CROP_EXTENT / (1.0 + 2.0 * roi_pad), 0.60, 1.0)))

    @classmethod
    def from_model(cls, pose_model: object, tta: str, roi_pad: float) -> BatchedRTMPose | None:
        """Wrap an rtmlib RTMPose, or return None when it cannot take a dynamic batch."""
        size = getattr(pose_model, "model_input_size", None)
        if getattr(pose_model, "backend", None) != "onnxruntime" or not isinstance(size, (tuple, list)):
            return None
        if getattr(pose_model, "mean", None) is None or getattr(pose_model, "to_openpose", False):
            return None
        session = pose_model.session
        if isinstance(session.get_inputs()[0].shape[0], int):
            return None
        return cls(session, tuple(size), pose_model.mean, pose_model.std, tta=tta, roi_pad=roi_pad)

    def _crop(
        self, image: np.ndarray, bbox: np.ndarray, scale: float, out: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Write the normalized crop (and its mirror image, if out has room for two) and return centre and size."""
        x1, y1, x2, y2 = (float(v) for v in bbox)
        centre = np.array([0.5 * (x1 + x2), 0.5 * (y1 + y2)])
        bw = (x2 - x1) * _BBOX_PADDING * scale
        bh = (y2 - y1) * _BBOX_PADDING * scale
        aspect = self._w / self._h
        if bw > bh * aspect:
            bh = bw / aspect
        else:
            bw = bh * aspect
        sx, sy = self._w / bw, self._h / bh
        warp = np.array([[sx, 0.0, 0.5 * self._w - centre[0] * sx], [0.0, sy, 0.5 * self._h - centre[1] * sy]])
        patch = cv2.warpAffine(image, warp, (self._w, self._h), flags=cv2.INTER_LINEAR)
        for channel, table in enumerate(self._normalized):
            cv2.LUT(cv2.extractChannel(patch, channel), table, out[0, channel])
            if len(out) > 1:
                cv2.flip(out[0, channel], 1, out[1, channel])
        return centre, np.array([bw, bh])

    def __call__(self, items: Sequence[tuple[np.ndarray, np.ndarray]]) -> list[tuple[np.ndarray, np.ndarray]]:
        """Return [(keypoints (K, 2), scores (K,)), ...] in image pixels, one entry per (image, bbox) item."""
        if not items:
            return []
        flip = self.tta != "off"
        views = 2 if flip else 1
        size = len(items) * len(self._scales) * views
        if len(self._batch) < size:  # reused between calls: touching 5 MB of fresh memory costs over a millisecond
            self._batch = np.empty((size, *self._batch.shape[1:]), dtype=np.float32)
        batch = self._batch[:size]
        crops: list[tuple[np.ndarray, np.ndarray]] = []
        for image, bbox in items:
            for scale in self._scales:
                start = len(crops) * views
                crops.append(self._crop(image, bbox, scale, batch[start : start + views]))
        simcc_x, simcc_y = self._session.run(None, {self._input_name: batch})

        if flip:
            mirror = list(HALPE26_FLIP)
            unflipped = simcc_x[1::2][:, mirror][:, :, ::-1]
            # Pixel x maps to (W - 1 - x), which is one SimCC bin short of a plain array reversal.
            unflipped = np.concatenate([unflipped[:, :, 1:], unflipped[:, :, -1:]], axis=2)
            simcc_x = 0.5 * (simcc_x[0::2] + unflipped)
            simcc_y = 0.5 * (simcc_y[0::2] + simcc_y[1::2][:, mirror])

        px, vx = refine_simcc_peak(simcc_x)
        py, vy = refine_simcc_peak(simcc_y)
        crop_scores = 0.5 * (vx + vy)
        centres = np.stack([c for c, _ in crops])[:, None, :]
        sizes = np.stack([s for _, s in crops])[:, None, :]
        crop_kpts = np.stack([px, py], axis=-1) / _SIMCC_SPLIT / (self._w, self._h) * sizes + centres - 0.5 * sizes

        n_scales = len(self._scales)
        shape = (len(items), n_scales) + crop_scores.shape[1:]
        crop_scores = crop_scores.reshape(shape)
        crop_kpts = crop_kpts.reshape(shape + (2,))
        weights = np.maximum(crop_scores, 1e-6)[..., None]
        kpts = (crop_kpts * weights).sum(axis=1) / weights.sum(axis=1)
        scores = crop_scores.mean(axis=1)
        return [(kpts[i], scores[i]) for i in range(len(items))]


__all__ = ["BatchedRTMPose", "HALPE26_FLIP", "POSE_TTA_MODES", "refine_simcc_peak"]
