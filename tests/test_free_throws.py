"""Landing-coordinate accuracy only; these tests do not measure physical catches."""
import cv2
import numpy as np
import pytest

from tools.eval_throws import make_throw
from trajectory.config import Config
from trajectory.mock_vision import MockStereoCamera
from trajectory.pipeline import TrajectoryEngine
from vision.stereo_tracker import StereoCalibration

HOME = (0.0, 0.69)


def _final_target(pk):
    cfg = Config()
    cfg.engine.home_x, cfg.engine.home_y = HOME
    eng, last = TrajectoryEngine(cfg), None
    for p in pk:
        c = eng.update(p)
        if c is not None and c.kind == "target":
            last = c
        if c is not None and c.kind == "home":
            break
    return last


@pytest.mark.parametrize("kind", ["vertical", "sideways", "away", "tissue_vertical"])
@pytest.mark.parametrize("fps", [30, 60])
def test_non_approaching_throws_have_accurate_targets(kind, fps):
    rng = np.random.default_rng(100)
    hits = n = 0
    for _ in range(40):
        pk, land = make_throw(kind, rng, HOME, fps, 0.02)
        if land is None:
            continue
        n += 1
        c = _final_target(pk)
        if c is not None and np.hypot(c.x + HOME[0] - land[0], c.y + HOME[1] - land[1]) < 0.12:
            hits += 1
    assert hits / n >= 0.80, f"{kind}@{fps}fps: only {hits}/{n} targets within 12cm"


def test_require_approach_restores_old_behaviour():
    rng = np.random.default_rng(5)
    pk, _ = make_throw("vertical", rng, HOME, 30, 0.02)
    cfg = Config()
    cfg.filt.require_approach = True
    eng = TrajectoryEngine(cfg)
    assert not any((eng.update(p) or None) and eng.state == "ACTIVE" for p in pk)


def test_walker_with_noise_never_confirmed_on_slow_path():
    from trajectory.throw_filter import ThrowFilter
    for s in range(30):
        f = ThrowFilter()
        cam = MockStereoCamera(seed=s, noise_std_meters=0.02)
        for p in cam.generate_walker(duration=3.0):
            ok, _ = f.process_frame(p)
            assert not (ok and f._strict_track), f"slow path confirmed a walker (seed {s})"


def test_scaled_calibration_matches_full_size_projection():
    full = StereoCalibration.ideal(1280, 720, focal_px=1200.0, baseline_m=0.12)
    small = full.scaled(640)
    assert small.image_size == (640, 360)
    assert small.focal == pytest.approx(600.0)
    assert small.baseline == pytest.approx(full.baseline)


def test_scaled_calibration_shrinks_rectification_maps():
    w, h = 1280, 720
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    full = StereoCalibration.ideal(w, h, 1200.0)
    full.map1 = full.map2 = (gx, gy)               # identity rectification
    small = full.scaled(640)
    noise = np.random.default_rng(0).integers(0, 255, (360, 640, 3), dtype=np.uint8)
    img = cv2.GaussianBlur(noise, (0, 0), 3)
    l, r = small.rectify(img, img)
    assert np.abs(l.astype(int) - img.astype(int)).mean() < 0.5
    assert np.abs(r.astype(int) - img.astype(int)).mean() < 0.5
