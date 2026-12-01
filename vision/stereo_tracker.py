"""Stereo detection + 3D triangulation (matches the proposal: OpenCV background
subtraction + contour filtering, no pretrained detector).

Pipeline per frame pair:
    rectify L/R -> MOG2 background subtraction -> morphology -> contours ->
    pick the best ball-sized blob in each image -> epipolar check (same row) ->
    disparity -> 3D point in camera frame -> convert to the shared world frame.

World frame (shared with trajectory/):  X right (m), Y forward depth (m), Z up (m).
"""
import json
import os
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Optional, Tuple

import cv2
import numpy as np

from .yoloe_detector import YOLOETrashDetector, object_family


# ----------------------------------------------------------------- calibration
@dataclass
class StereoCalibration:
    """Rectified stereo rig. P1/P2 are the 3x4 rectified projection matrices."""
    image_size: Tuple[int, int]            # (width, height)
    P1: np.ndarray
    P2: np.ndarray
    map1: Optional[Tuple[np.ndarray, np.ndarray]] = None   # left rectify maps (None = already rectified)
    map2: Optional[Tuple[np.ndarray, np.ndarray]] = None

    @classmethod
    def ideal(cls, width=640, height=480, focal_px=600.0, baseline_m=0.12):
        """Already-rectified pinhole pair (used by tests / the simulator)."""
        cx, cy = width / 2.0, height / 2.0
        P1 = np.array([[focal_px, 0, cx, 0], [0, focal_px, cy, 0], [0, 0, 1, 0]], dtype=float)
        P2 = P1.copy()
        P2[0, 3] = -focal_px * baseline_m
        return cls((width, height), P1, P2)

    def save(self, path: str):
        d = dict(size=np.array(self.image_size), P1=self.P1, P2=self.P2)
        if self.map1 is not None:
            d.update(m1x=self.map1[0], m1y=self.map1[1], m2x=self.map2[0], m2y=self.map2[1])
        np.savez_compressed(path, **d)

    @classmethod
    def load(cls, path: str):
        d = np.load(path)
        maps = ("m1x" in d.files)
        return cls(tuple(int(v) for v in d["size"]), d["P1"], d["P2"],
                   (d["m1x"], d["m1y"]) if maps else None,
                   (d["m2x"], d["m2y"]) if maps else None)

    @property
    def focal(self): return float(self.P1[0, 0])
    @property
    def baseline(self): return float(-self.P2[0, 3] / self.P2[0, 0])

    def scaled(self, width: int) -> "StereoCalibration":
        """Same rig expressed at a smaller image width (aspect kept).

        Lets the tracker run its pixel-tuned detector on a downscaled copy of a 720p/1080p
        stream: projection matrices are scaled, and the rectification maps are shrunk and
        their pixel values rescaled, so 3D results are identical to running at full size.
        """
        w, h = self.image_size
        if width >= w:
            return self
        s = width / float(w)
        nh = int(round(h * s))
        S = np.diag([s, s, 1.0])
        P1, P2 = S @ self.P1, S @ self.P2

        def shrink(maps):
            if maps is None:
                return None
            # resize() samples the map at each small pixel's centre; the stored source coordinate
            # must then be converted between pixel grids: x_small = (X_full + 0.5) * s - 0.5
            mx = (cv2.resize(maps[0], (width, nh), interpolation=cv2.INTER_LINEAR) + 0.5) * s - 0.5
            my = (cv2.resize(maps[1], (width, nh), interpolation=cv2.INTER_LINEAR) + 0.5) * s - 0.5
            return mx.astype(np.float32), my.astype(np.float32)

        return StereoCalibration((width, nh), P1, P2, shrink(self.map1), shrink(self.map2))

    def rectify(self, left, right):
        if self.map1 is None:
            return left, right
        return (cv2.remap(left, *self.map1, cv2.INTER_LINEAR),
                cv2.remap(right, *self.map2, cv2.INTER_LINEAR))


@dataclass
class RigGeometry:
    """Where the camera pair sits in the world (measure with a tape + phone level)."""
    cam_height_m: float = 1.0      # lens height above the floor
    pitch_deg: float = 0.0         # downward tilt of the optical axis (positive = looking down)
    cam_x_m: float = 0.0           # lateral offset of the rig centre (world X)
    cam_y_m: float = 0.0           # forward offset (world Y) of the rig from the origin

    def cam_to_world(self, xc, yc, zc):
        th = np.radians(self.pitch_deg)
        X = xc + self.cam_x_m
        Y = -yc * np.sin(th) + zc * np.cos(th) + self.cam_y_m
        Z = self.cam_height_m - yc * np.cos(th) - zc * np.sin(th)
        return float(X), float(Y), float(Z)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(**json.load(f))


# -------------------------------------------------------------------- detector
@dataclass
class DetectorConfig:
    history: int = 300
    var_threshold: float = 32.0
    learning_rate: float = 0.015   # fast enough to clear settled background shifts, slow enough to keep throws
    min_area: float = 65.0         # px; rejects 45-65 px sensor/lighting flicker specks
    max_area: float = 20000.0      # px; allows fast motion-blurred ball streaks while person masker filters people
    max_row_diff_px: float = 40.0  # epipolar tolerance (covers 30 Hz sub-frame blur/skew on fast streaks)
    max_prealign_row_diff_px: float = 65.0  # pre-alignment row tolerance for sub-frame camera skew
    min_disparity_px: float = 2.0
    max_depth_m: float = 8.0
    max_area_ratio: float = 5.0    # max L/R blob area ratio for stereo pairing
    open_kernel: int = 3
    close_kernel: int = 5          # bridge fragmented motion-blurred streaks before noise opening
    dilate_iter: int = 2
    warmup_frames: int = 15        # background model learns first
    person_exclusion_px: int = 20  # ignore untracked blobs this close to a large (person-sized) blob
    use_frame_diff: bool = True    # require recent frame-to-frame motion to block exposure-drift wall locks
    frame_diff_thresh: int = 28
    person_fast_bypass_px: float = 999.0  # disabled (>100): avoids latching onto swinging limbs/shirt folds inside person boxes
    max_candidates: int = 8


class BlobDetector:
    def __init__(self, cfg: Optional[DetectorConfig] = None):
        self.cfg = cfg or DetectorConfig()
        self.bg = cv2.createBackgroundSubtractorMOG2(
            history=self.cfg.history, varThreshold=self.cfg.var_threshold, detectShadows=False)
        k = self.cfg.open_kernel
        ck = self.cfg.close_kernel
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        self.close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ck, ck))
        self._prev_gray = None
        self._gray_hist = []
        self._prev_raw_xy = []
        self._in_person_streak = 0
        self.frames = 0

    def detect_candidates(self, frame_bgr, last_xy=None, max_candidates=None, ignore_boxes=None):
        """Return up to `max_candidates` blobs as [(cx, cy, area, score), ...] sorted best-first."""
        c = self.cfg
        limit = c.max_candidates if max_candidates is None else max_candidates
        gray_raw = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
        gray = cv2.GaussianBlur(gray_raw, (3, 3), 0)
        lr = -1 if self.frames < c.warmup_frames else c.learning_rate
        mask = self.bg.apply(gray, learningRate=lr)
        self.frames += 1
        self._gray_hist.append(gray)
        if len(self._gray_hist) > 5:
            self._gray_hist.pop(0)
        if self.frames <= c.warmup_frames:
            self._prev_gray = gray
            return []

        motion_gate = None
        if c.use_frame_diff and self._prev_gray is not None:
            diff = cv2.absdiff(gray, self._prev_gray)
            _, diff_mask = cv2.threshold(diff, c.frame_diff_thresh, 255, cv2.THRESH_BINARY)
            # Short 4-frame motion gate kills slow auto-exposure drift on static walls/furniture
            # without altering the current-frame blob centroid.
            gate = diff_mask
            if len(self._gray_hist) > 1:
                _, dm = cv2.threshold(cv2.absdiff(gray, self._gray_hist[0]), c.frame_diff_thresh, 255, cv2.THRESH_BINARY)
                gate = cv2.bitwise_or(diff_mask, dm)
            # Guard against global exposure/auto-gain jumps lighting up the entire frame.
            if np.count_nonzero(gate) < 0.15 * gate.size:
                motion_gate = gate
            # absdiff also contains the object's previous position. Keep it only as a gate;
            # adding those pixels to foreground makes proximity tracking follow a ghost.
        self._prev_gray = gray

        # Close first to bridge fragmented motion-blurred streaks, then open to drop isolated specks.
        if c.close_kernel > 1:
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.close_kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        mask = cv2.dilate(mask, self.kernel, iterations=c.dilate_iter)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        person_zone = None
        if c.person_exclusion_px > 0:
            big = [k for k in cnts if cv2.contourArea(k) > c.max_area]
            if big:
                person_zone = np.zeros(mask.shape[:2], np.uint8)
                cv2.drawContours(person_zone, big, -1, 255, -1)
                e = 2 * c.person_exclusion_px + 1
                person_zone = cv2.dilate(person_zone, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (e, e)))

        candidates = []
        raw_xy = []
        self._in_person_streak = 0
        for cnt in cnts:
            area = cv2.contourArea(cnt)
            if not (c.min_area <= area <= c.max_area):
                continue
            if motion_gate is not None:
                x, y, bw, bh = cv2.boundingRect(cnt)
                if not np.any(motion_gate[y:y + bh, x:x + bw]):
                    continue
            per = cv2.arcLength(cnt, True)
            circ = 4 * np.pi * area / (per * per + 1e-6)
            m = cv2.moments(cnt)
            if m["m00"] == 0:
                continue
            cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
            raw_xy.append((cx, cy))
            if ignore_boxes:
                in_person = any(x1 - 22 <= cx <= x2 + 22 and y1 - 12 <= cy <= y2 + 12
                                for x1, y1, x2, y2 in ignore_boxes)
                if in_person:
                    # A thrown ball moves >= person_fast_bypass_px/frame across the torso;
                    # slow limb/torso motion stays suppressed.
                    prev_step = min(
                        (np.hypot(cx - px, cy - py) for px, py in self._prev_raw_xy),
                        default=0.0,
                    )
                    fast_ball = c.person_fast_bypass_px <= prev_step <= 100.0 and area <= 6000.0 and circ >= 0.25
                    if not fast_ball:
                        continue
            if person_zone is not None and person_zone[int(cy), int(cx)]:
                # Keep an already-tracked object even if its path crosses near a person.
                if last_xy is None or np.hypot(cx - last_xy[0], cy - last_xy[1]) > 80.0:
                    continue
            if last_xy is not None:
                prox = 1.0 / (1.0 + np.hypot(cx - last_xy[0], cy - last_xy[1]) / 60.0)
                score = 1.5 * prox + 0.25 * circ
            else:
                # Favor larger foreground blobs over faint floor shadows/noise specks.
                score = 0.25 * circ + 0.35 * min(area / 2500.0, 1.0)
            candidates.append((float(cx), float(cy), float(area), float(score)))
        self._prev_raw_xy = raw_xy
        candidates.sort(key=lambda item: item[3], reverse=True)
        return candidates[:limit]

    def detect(self, frame_bgr, last_xy=None):
        """Returns (cx, cy, area) of the best ball-sized blob, or None."""
        cands = self.detect_candidates(frame_bgr, last_xy=last_xy, max_candidates=1)
        if not cands:
            return None
        cx, cy, area, _ = cands[0]
        return cx, cy, area


class AsyncPersonMasker:
    """Runs pretrained YOLOv8n (class 0 = person) at ~6-7 Hz on 2 CPU threads so passersby
    are masked out without starving the 30 FPS OpenCV tracker."""

    def __init__(self, model_path: str = "yolov8n.pt", conf: float = 0.25,
                 imgsz: int = 256, device: str = "cpu", ttl_s: float = 0.4,
                 min_interval_s: float = 0.14):
        import torch
        from ultralytics import YOLO
        torch.set_num_threads(min(2, max(1, torch.get_num_threads())))
        self.model = YOLO(model_path)
        self.conf = float(conf)
        self.imgsz = int(imgsz)
        self.device = device
        self.ttl_s = float(ttl_s)
        self.min_interval_s = float(min_interval_s)
        self._lock = threading.Lock()
        self._pending = None
        self._event = threading.Event()
        self._boxes = ([], [])
        self._boxes_t = 0.0
        self._stop = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        last_run = 0.0
        while not self._stop:
            self._event.wait(timeout=0.1)
            self._event.clear()
            if self._stop:
                break
            now = time.monotonic()
            wait = self.min_interval_s - (now - last_run)
            if wait > 0:
                time.sleep(wait)
            with self._lock:
                pair = self._pending
                self._pending = None
            if pair is None:
                continue
            last_run = time.monotonic()
            res = self.model.predict(
                [pair[0], pair[1]], imgsz=self.imgsz, conf=self.conf,
                classes=[0], device=self.device, verbose=False,
            )
            bl = [tuple(map(int, b.xyxy[0].tolist())) for b in (res[0].boxes or [])]
            br = [tuple(map(int, b.xyxy[0].tolist())) for b in (res[1].boxes or [])]
            with self._lock:
                # Inference time is part of mask age; an old result is not fresh on arrival.
                self._boxes_t = pair[2]
                self._boxes = (bl, br) if time.monotonic() - self._boxes_t <= self.ttl_s else ([], [])

    def update_and_get(self, left, right):
        submittedAt = time.monotonic()
        with self._lock:
            self._pending = (left, right, submittedAt)
            if submittedAt - self._boxes_t > self.ttl_s:
                self._boxes = ([], [])
            boxes = self._boxes
        self._event.set()
        return boxes

    def close(self):
        self._stop = True
        self._event.set()
        self._thread.join(timeout=2.0)


# --------------------------------------------------------------------- tracker
class StereoTracker:
    """Frame pair in -> packet dict out (the format trajectory/ expects)."""

    def __init__(self, calib: StereoCalibration, rig: Optional[RigGeometry] = None,
                 det_cfg: Optional[DetectorConfig] = None, detector_backend: str = "blob",
                 yolo_model: str = "yoloe-26n-seg.pt", yolo_confidence: float = 0.18,
                 yolo_device: str = "cpu", person_mask: bool = False,
                 person_model: str = "yolov8n.pt", person_masker=None,
                 det_width: Optional[int] = None):
        # Detection runs at <= det_width px wide (all pixel thresholds are tuned for 640x480).
        # Higher-resolution / 60 fps streams are shrunk first; 3D output is unchanged.
        self.full_size = calib.image_size
        self.det_width = det_width
        if det_width and det_width < calib.image_size[0]:
            calib = calib.scaled(int(det_width))
        self.det_size = calib.image_size
        self.det_scale = self.full_size[0] / float(self.det_size[0])   # full px = det px * det_scale
        self.calib = calib
        self.rig = rig or RigGeometry()
        self.cfg = det_cfg or DetectorConfig()
        self.detector_backend = detector_backend
        self.preview_frames = None
        self.person_masker = person_masker
        if self.person_masker is None and person_mask and detector_backend == "blob":
            if os.path.exists(person_model):
                self.person_masker = AsyncPersonMasker(model_path=person_model, device=yolo_device)
        if detector_backend == "blob":
            self.det_l = BlobDetector(self.cfg)
            self.det_r = BlobDetector(self.cfg)
            self.yolo_detector = None
        elif detector_backend == "yoloe":
            self.det_l = self.det_r = None
            self.yolo_detector = YOLOETrashDetector(
                model_path=yolo_model, confidence=yolo_confidence, device=yolo_device
            )
        else:
            raise ValueError(f"Unsupported detector backend: {detector_backend!r}")
        self._last_l = None
        self._last_r = None
        self._miss_count = 0
        self._prev = {"L": None, "R": None}
        self.last_debug = {"n_l": 0, "n_r": 0, "reason": "init"}

    @staticmethod
    def _select_yolo_pair(left_items, right_items, last_left=None):
        candidates = []
        for left in left_items:
            for right in right_items:
                if object_family(left.label) != object_family(right.label):
                    continue
                row_error = abs(left.center[1] - right.center[1])
                disparity = left.center[0] - right.center[0]
                if row_error > 14.0 or disparity <= 2.0:
                    continue
                ratio = max(left.area, right.area) / max(1.0, min(left.area, right.area))
                if ratio > 8.0:
                    continue
                score = row_error / 14.0 + 0.10 * abs(np.log(ratio))
                score -= 0.35 * (left.confidence + right.confidence)
                if last_left is not None:
                    score += 0.25 * np.hypot(
                        left.center[0] - last_left[0], left.center[1] - last_left[1]
                    ) / 100.0
                candidates.append((score, left, right))
        if not candidates:
            return None
        _, left, right = min(candidates, key=lambda item: item[0])
        return left, right

    def triangulate(self, ul, vl, ur, vr, check_row: bool = True) -> Optional[Tuple[float, float, float]]:
        c = self.cfg
        if check_row and abs(vl - vr) > c.max_row_diff_px:
            return None
        d = ul - ur
        if d < c.min_disparity_px:
            return None
        pts = cv2.triangulatePoints(self.calib.P1, self.calib.P2,
                                    np.array([[ul], [vl]], dtype=float),
                                    np.array([[ur], [vr]], dtype=float))
        xc, yc, zc = (pts[:3, 0] / pts[3, 0]).tolist()
        if not (0.2 < zc < c.max_depth_m):
            return None
        return xc, yc, zc

    def _align(self, key, t_cam, u, v, t_ref, max_dt=0.10):
        """Move a detection from its own capture time to t_ref using that camera's own motion.

        Two phones are never exactly in sync. A ball moving sideways at 1.5 m/s with the
        cameras only 8 ms out of step gives ~25 cm depth error (12 cm baseline); moving each
        detection to the common time first brings that down to ~2 cm.
        """
        prev = self._prev[key]
        self._prev[key] = (t_cam, u, v)
        if prev is None or abs(t_ref - t_cam) < 1e-4:
            return u, v
        dt = t_cam - prev[0]
        if not (1e-4 < dt <= max_dt):
            return u, v
        if dt > 0.05:
            # One skipped frame must not disable stereo timing correction for an intact track.
            lastXY = self._last_l if key == "L" else self._last_r
            if (lastXY is None or self._miss_count > 2 or abs(t_ref - t_cam) > 0.02
                    or np.hypot(u - lastXY[0], v - lastXY[1]) > 80.0):
                return u, v
        k = (t_ref - t_cam) / dt
        return u + (u - prev[1]) * k, v + (v - prev[2]) * k

    def _select_blob_pair(self, cand_l, cand_r, async_skew: bool = False):
        """Jointly match left and right blob candidates by epipolar row, disparity, area, and continuity."""
        c = self.cfg
        row_limit = c.max_prealign_row_diff_px if async_skew else c.max_row_diff_px
        best = None
        for dl in cand_l:
            ul, vl, al, sl = dl
            for dr in cand_r:
                ur, vr, ar, sr = dr
                row_err = abs(vl - vr)
                if row_err > row_limit:
                    continue
                if ul - ur < c.min_disparity_px:
                    continue
                ratio = max(al, ar) / max(1.0, min(al, ar))
                if ratio > c.max_area_ratio:
                    continue
                p = self.triangulate(ul, vl, ur, vr, check_row=False)
                if p is None:
                    continue
                wz = self.rig.cam_to_world(*p)[2]
                cost = ((row_err / max(row_limit, 1e-6)) + 0.20 * abs(np.log(ratio))
                        - 0.15 * (sl + sr) - 0.25 * min((al + ar) / 5000.0, 1.0))
                if wz < 0.22:
                    cost += 1.5
                if self._last_l is not None:
                    cost += 0.35 * np.hypot(ul - self._last_l[0], vl - self._last_l[1]) / 80.0
                if self._last_r is not None:
                    cost += 0.35 * np.hypot(ur - self._last_r[0], vr - self._last_r[1]) / 80.0
                if best is None or cost < best[0]:
                    best = (cost, dl[:3], dr[:3])
        if best is None:
            return None
        return best[1], best[2]

    def _record_miss(self, reason: str, n_l: int, n_r: int, persons_l=(), persons_r=()):
        self._miss_count += 1
        if self._miss_count > 2:
            self._last_l = None
            self._last_r = None
        self.last_debug = {"n_l": n_l, "n_r": n_r, "reason": reason,
                           "persons_l": list(persons_l), "persons_r": list(persons_r)}

    def process(self, left, right, t: Optional[float] = None,
                t_left: Optional[float] = None, t_right: Optional[float] = None) -> dict:
        """t: reference time of the pair. t_left/t_right: each camera's own capture time (same
        clock, offset applied; `StereoCameras.last_times`). If they differ from t, each detection
        is moved to t before triangulation."""
        t = time.monotonic() if t is None else t
        t_left = t if t_left is None else t_left
        t_right = t if t_right is None else t_right
        if left.shape[1] != self.det_size[0]:
            dsize = self.det_size
            left = cv2.resize(left, dsize, interpolation=cv2.INTER_AREA)
            right = cv2.resize(right, dsize, interpolation=cv2.INTER_AREA)
        left, right = self.calib.rectify(left, right)
        self.preview_frames = (left, right)
        confidence, object_class = 1.0, "unknown"
        n_l = n_r = 0
        if self.detector_backend == "yoloe":
            left_items = self.yolo_detector.detect(left)
            right_items = self.yolo_detector.detect(right)
            n_l, n_r = len(left_items), len(right_items)
            pair = self._select_yolo_pair(left_items, right_items, self._last_l)
            if pair is None:
                dl = dr = None
            else:
                item_l, item_r = pair
                dl = (item_l.center[0], item_l.center[1], item_l.area)
                dr = (item_r.center[0], item_r.center[1], item_r.area)
                confidence = min(item_l.confidence, item_r.confidence)
                object_class = item_l.label
        else:
            boxes_l, boxes_r = (
                self.person_masker.update_and_get(left, right)
                if self.person_masker is not None else ([], [])
            )
            cand_l = self.det_l.detect_candidates(left, self._last_l, ignore_boxes=boxes_l)
            cand_r = self.det_r.detect_candidates(right, self._last_r, ignore_boxes=boxes_r)
            n_l, n_r = len(cand_l), len(cand_r)
            pair = self._select_blob_pair(
                cand_l, cand_r, async_skew=abs(t_left - t_right) > 1e-4
            ) if cand_l and cand_r else None
            if pair is None:
                dl = (cand_l[0][:3] if cand_l else None)
                dr = (cand_r[0][:3] if cand_r else None)
            else:
                dl, dr = pair

        pkt = {"timestamp": t, "detected": False, "X": 0.0, "Y": 0.0, "Z": 0.0,
               "blob_area": 0.0, "detection_confidence": 0.0, "object_class": "unknown"}
        if dl is None:
            self._prev["L"] = None
        if dr is None:
            self._prev["R"] = None
        if self.detector_backend == "blob" and (
            self.det_l.frames <= self.cfg.warmup_frames or self.det_r.frames <= self.cfg.warmup_frames
        ):
            self._record_miss("warmup", n_l, n_r,
                              boxes_l if self.detector_backend == "blob" else (),
                              boxes_r if self.detector_backend == "blob" else ())
            return pkt
        if dl is None or dr is None or pair is None:
            if n_l == 0 and n_r == 0:
                reason = "no_motion"
            elif n_l == 0:
                reason = "no_left"
            elif n_r == 0:
                reason = "no_right"
            else:
                reason = "no_stereo_match"
            self._record_miss(reason, n_l, n_r,
                              boxes_l if self.detector_backend == "blob" else (),
                              boxes_r if self.detector_backend == "blob" else ())
            return pkt

        ul, vl = self._align("L", t_left, dl[0], dl[1], t)
        ur, vr = self._align("R", t_right, dr[0], dr[1], t)
        p = self.triangulate(ul, vl, ur, vr)
        if p is None:
            self._record_miss("triangulate_fail", n_l, n_r,
                              boxes_l if self.detector_backend == "blob" else (),
                              boxes_r if self.detector_backend == "blob" else ())
            return pkt
        self._miss_count = 0
        self._last_l = (dl[0], dl[1])
        self._last_r = (dr[0], dr[1])
        self.last_debug = {"n_l": n_l, "n_r": n_r, "reason": "ok",
                           "ul": ul, "vl": vl, "ur": ur, "vr": vr,
                           "persons_l": boxes_l if self.detector_backend == "blob" else [],
                           "persons_r": boxes_r if self.detector_backend == "blob" else []}
        X, Y, Z = self.rig.cam_to_world(*p)
        pkt.update(detected=True, X=X, Y=Y, Z=Z, blob_area=float(0.5 * (dl[2] + dr[2])),
                   detection_confidence=float(confidence), object_class=object_class)
        return pkt

    def close(self):
        if self.person_masker is not None:
            self.person_masker.close()
