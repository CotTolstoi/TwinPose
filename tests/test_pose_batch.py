"""Tests for batched RTMPose decoding (no GPU or model files needed)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from tracker_stage2.pose_batch import HALPE26_FLIP, BatchedRTMPose, refine_simcc_peak

W, H = 192, 256


def _bump(centres: np.ndarray, bins: int, sigma: float = 6.0) -> np.ndarray:
    grid = np.arange(bins, dtype=np.float64)
    return np.exp(-0.5 * ((grid - centres[..., None]) / sigma) ** 2).astype(np.float32)


class _FakeSession:
    """Stands in for RTMPose: finds one bright dot per crop and reports it for every joint."""

    def __init__(self, lateral: bool = False) -> None:
        self.batch_sizes: list[int] = []
        self.lateral = lateral

    def get_inputs(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(name="input", shape=["batch", 3, H, W])]

    def run(self, _outputs: object, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        x = feed["input"].astype(np.float64)
        self.batch_sizes.append(len(x))
        mass = np.clip(x[:, 0] - x[:, 0].min(axis=(1, 2), keepdims=True), 0.0, None)
        total = mass.sum(axis=(1, 2))
        cx = (mass.sum(axis=1) * np.arange(W)).sum(axis=1) / total
        cy = (mass.sum(axis=2) * np.arange(H)).sum(axis=1) / total
        kx = np.repeat(cx[:, None] * 2.0, 26, axis=1)
        if self.lateral:  # joints sit left/right of the dot according to anatomical side
            side = np.array([np.sign(HALPE26_FLIP[j] - j) for j in range(26)], dtype=np.float64)
            kx = kx + 20.0 * side[None, :]
        ky = np.repeat(cy[:, None] * 2.0, 26, axis=1)
        return [_bump(kx, W * 2), _bump(ky, H * 2)]


def _image_with_dot(x: float, y: float) -> np.ndarray:
    yy, xx = np.mgrid[0:720, 0:1280]
    dot = 255.0 * np.exp(-0.5 * (((xx - x) / 9.0) ** 2 + ((yy - y) / 9.0) ** 2))
    return np.repeat(dot[..., None], 3, axis=2).astype(np.uint8)


def test_refine_simcc_peak_is_sub_bin_accurate_and_keeps_borders() -> None:
    centres = np.array([[100.3, 57.75, 200.0]])
    pos, val = refine_simcc_peak(_bump(centres, 384))
    np.testing.assert_allclose(pos, centres, atol=0.03)
    assert np.all(val > 0.98)

    border = np.zeros((1, 2, 384), dtype=np.float32)
    border[0, 0, 0] = 1.0
    border[0, 1, 383] = 1.0
    np.testing.assert_allclose(refine_simcc_peak(border)[0], [[0.0, 383.0]])


def test_flip_table_is_an_involution() -> None:
    assert sorted(HALPE26_FLIP) == list(range(26))
    assert all(HALPE26_FLIP[HALPE26_FLIP[j]] == j for j in range(26))


@pytest.mark.parametrize(("tta", "per_item"), [("off", 1), ("flip", 2), ("full", 4)])
def test_all_cameras_share_one_batch_and_map_back_to_image_pixels(tta: str, per_item: int) -> None:
    session = _FakeSession()
    model = BatchedRTMPose(session, (W, H), (0.0,) * 3, (1.0,) * 3, tta=tta)
    items = [
        (_image_with_dot(640.4, 350.7), np.array([500.0, 100.0, 780.0, 640.0], dtype=np.float32)),
        (_image_with_dot(300.0, 420.0), np.array([180.0, 150.0, 460.0, 700.0], dtype=np.float32)),
    ]
    out = model(items)
    assert session.batch_sizes == [2 * per_item]
    np.testing.assert_allclose(out[0][0], np.tile([640.4, 350.7], (26, 1)), atol=0.6)
    np.testing.assert_allclose(out[1][0], np.tile([300.0, 420.0], (26, 1)), atol=0.6)
    assert out[0][1].shape == (26,)
    assert model([]) == []


def test_network_input_is_the_normalized_crop_and_its_mirror_image() -> None:
    session, feeds = _FakeSession(), []
    run = session.run
    session.run = lambda outputs, feed: (feeds.append(feed["input"].copy()), run(outputs, feed))[1]  # type: ignore
    mean, std = (123.675, 116.28, 103.53), (58.395, 57.12, 57.375)
    model = BatchedRTMPose(session, (W, H), mean, std, tta="flip")
    image = np.random.default_rng(3).integers(0, 256, (H, W, 3), dtype=np.uint8)
    bbox = np.array([0.1 * W, 0.1 * H, 0.9 * W, 0.9 * H])  # with the 25 % padding exactly the whole image
    model([(image, bbox)] * 2)
    model([(image, bbox)])
    scale = 1.0 / np.asarray(std, dtype=np.float32)
    expected = ((image.astype(np.float32) - np.asarray(mean, dtype=np.float32)) * scale).transpose(2, 0, 1)
    for batch in feeds:
        for i, crop in enumerate(batch):
            np.testing.assert_array_equal(crop, expected[:, :, ::-1] if i % 2 else expected)
    assert [len(batch) for batch in feeds] == [4, 2]


def test_flip_average_does_not_swap_left_and_right() -> None:
    """In the mirrored crop the network still labels by its own left/right, so joints must be swapped back."""
    items = [(_image_with_dot(640.0, 350.0), np.array([500.0, 100.0, 780.0, 640.0], dtype=np.float32))]
    plain = BatchedRTMPose(_FakeSession(lateral=True), (W, H), (0.0,) * 3, (1.0,) * 3, tta="off")(items)[0][0]
    flipped = BatchedRTMPose(_FakeSession(lateral=True), (W, H), (0.0,) * 3, (1.0,) * 3, tta="flip")(items)[0][0]
    np.testing.assert_allclose(flipped, plain, atol=0.6)
    assert plain[15, 0] > plain[16, 0]


def test_from_model_falls_back_when_batching_is_unsupported() -> None:
    good = SimpleNamespace(
        backend="onnxruntime", model_input_size=(W, H), mean=(0.0,) * 3, std=(1.0,) * 3, session=_FakeSession()
    )
    assert BatchedRTMPose.from_model(good, tta="full", roi_pad=0.3) is not None
    fixed = _FakeSession()
    fixed.get_inputs = lambda: [SimpleNamespace(name="input", shape=[1, 3, H, W])]  # type: ignore[method-assign]
    assert BatchedRTMPose.from_model(SimpleNamespace(**{**vars(good), "session": fixed}), "full", 0.3) is None
    assert BatchedRTMPose.from_model(SimpleNamespace(**{**vars(good), "backend": "opencv"}), "full", 0.3) is None
    with pytest.raises(ValueError):
        BatchedRTMPose(_FakeSession(), (W, H), (0.0,) * 3, (1.0,) * 3, tta="bogus")
