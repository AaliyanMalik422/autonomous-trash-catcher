"""Distinguish a real throw from walking people, hand waves and sensor noise.

A track is confirmed as a throw only when, after >= min_points valid detections:
  * blob size and height are plausible (not a person, not on the floor),
  * the motion is approaching the robot and within a plausible speed range,
  * X/Y are well described by straight lines and Z by a *gravity-constrained*
    parabola (free flight) -- walkers, waving hands and bouncing things fail this.
"""
from typing import List, Optional, Tuple

import numpy as np

from .config import FilterConfig, PredictorConfig, ZoneConfig


class ThrowFilter:
    def __init__(self, config: Optional[FilterConfig] = None,
                 zone: Optional[ZoneConfig] = None, g: Optional[float] = None):
        self.cfg = config or FilterConfig()
        self.zone = zone or ZoneConfig()
        self.g = g if g is not None else PredictorConfig().g
        self.trajectory_buffer: List[dict] = []
        self.last_reason = ""
        self._last_t: Optional[float] = None
        self._confirmed = False
        self._strict_track = False     # True if confirmed via the slow (non-approaching) path

    # ----------------------------------------------------------------- helpers
    def reset(self):
        self.trajectory_buffer = []
        self._last_t = None
        self._confirmed = False
        self._strict_track = False
        self.last_reason = "reset"

    def _in_zone(self, p) -> bool:
        z = self.zone
        return z.x_min <= p["X"] <= z.x_max and z.y_min <= p["Y"] <= z.y_max

    def _reject(self, reason):
        self.last_reason = reason
        return False, self.trajectory_buffer

    def _check_gap(self, t):
        if self._last_t is not None and t - self._last_t > self.cfg.max_gap_s:
            self.trajectory_buffer = []
            self._last_t = None
            self._confirmed = False

    # -------------------------------------------------------------- main entry
    def process_frame(self, pkt: dict) -> Tuple[bool, list]:
        """Returns (is_valid_throw, buffer_of_accepted_points)."""
        c = self.cfg
        t = pkt.get("timestamp", 0.0)
        self._check_gap(t)

        if not pkt.get("detected", False):
            return self._reject("not detected")

        area = pkt.get("blob_area", 0.0)
        if pkt.get("detection_confidence", 1.0) < 0.18:
            return self._reject("low detector confidence")
        if not (c.min_area <= area <= c.max_area):
            return self._reject("blob size")
        if pkt["Z"] < c.min_height_z:
            return self._reject("too low")
        if not self._in_zone(pkt):
            return self._reject("outside zone")

        buf = self.trajectory_buffer
        if buf:
            last = buf[-1]
            dt = t - last["timestamp"]
            if dt <= 0:
                return self._reject("non-monotonic time")
            d = np.sqrt((pkt["X"] - last["X"]) ** 2 + (pkt["Y"] - last["Y"]) ** 2
                        + (pkt["Z"] - last["Z"]) ** 2)
            if d > c.max_jump_m + c.max_speed * dt:
                return self._reject("jump outlier")

        buf.append(pkt)
        self._last_t = t
        if len(buf) > 80:
            del buf[0]

        if self._confirmed:          # latched: keep tracking until the track is lost
            # ...but re-check free-fall curvature on the longer baseline (cancels slow
            # non-throws such as a hand wave that initially looked like a parabola)
            if self._curvature_bad(buf):
                self._confirmed = False
                return self._reject("reconsidered: not free fall")
            self.last_reason = "throw"
            return True, buf

        # Keep only a fresh sliding window while unconfirmed so pre-throw arm/holding frames
        # do not poison the free-fall fit once the ball actually leaves the hand.
        unconf_window_s = max(c.min_duration_s + 0.08, 0.25,
                              0.0 if c.require_approach else c.free_min_duration_s + 0.1)
        while len(buf) > max(c.min_points, 10 if c.require_approach else 16) and (buf[-1]["timestamp"] - buf[1]["timestamp"]) >= unconf_window_s:
            del buf[0]
        if len(buf) < c.min_points:
            return self._reject(f"collecting ({len(buf)}/{c.min_points})")
        return self._validate(buf)

    # -------------------------------------------------------------- validation
    def _curvature_bad(self, buf) -> bool:
        c = self.cfg
        if len(buf) < 8:
            return False
        t = np.array([p["timestamp"] for p in buf])
        t = t - t[-1]
        if t[-1] - t[0] < c.reconsider_min_duration_s:
            return False
        z = np.array([p["Z"] for p in buf])
        return self._accel_bad(t, z, strict=not c.require_approach and self._strict_track)

    def _accel_bad(self, t, z, strict: bool = False) -> bool:
        """True if the vertical acceleration of the track is physically impossible for free flight.

        The tolerance grows with the fit's own standard error (short noisy tracks cannot measure
        acceleration well) and is lopsided: air drag makes light objects fall *slower* than g
        (acc closer to 0), whereas nothing in free flight falls *faster* than g.
        """
        c = self.cfg
        if len(t) < 4:
            return False
        coef, cov = None, None
        try:
            coef, cov = np.polyfit(t, z, 2, cov="unscaled")
        except Exception:
            coef = np.polyfit(t, z, 2)
        acc = 2.0 * coef[0]
        res = z - np.polyval(coef, t)
        dof = max(len(t) - 3, 1)
        s2 = max(float(np.sum(res ** 2) / dof), 0.012 ** 2)     # noise floor: 1.2 cm
        se = 2.0 * float(np.sqrt(s2 * cov[0, 0])) if cov is not None else 0.0
        tol = max(c.curvature_tol, c.curvature_sigmas * se)
        dev = acc + self.g                   # >0: falls slower than g, <0: faster than g
        vz_end = 2.0 * coef[0] * t[-1] + coef[1]
        hi = lo = tol
        if vz_end <= -c.drag_min_vz:         # clearly descending: drag makes it fall slower than g
            hi = tol + c.drag_tol
        elif vz_end >= c.drag_min_vz:        # clearly ascending: drag makes it slow down faster than g
            lo = tol + c.drag_up_tol
        if strict and acc > -c.free_min_gravity_frac * self.g:
            return True                      # not clearly accelerating downward -> walker / wave
        return dev > hi or dev < -lo

    def _validate(self, buf):
        """Confirm a free-flight track.

        Fast path: the original rule (approaching the cameras, ~0.1-0.25 s of data).
        Slow path (only if require_approach is False): vertical / sideways / away throws need a
        longer baseline and a stricter gravity check, because they cannot be told apart from a
        walker or waving hand by direction alone.
        """
        c = self.cfg
        t_end = buf[-1]["timestamp"]
        recent = [p for p in buf if t_end - p["timestamp"] <= self._FAST_WINDOW_S]
        reason = None
        if len(recent) >= c.min_points:
            reason = self._check(recent, strict=False)
            if reason is None:
                return self._confirm(strict=False)
        if c.require_approach:
            return self._reject(reason or "collecting")
        reason2 = self._check(buf, strict=True)
        if reason2 is None:
            return self._confirm(strict=True)
        return self._reject(reason2 if reason is None else reason)

    _FAST_WINDOW_S = 0.25

    def _confirm(self, strict: bool):
        self._confirmed = True
        self._strict_track = strict
        self.last_reason = "throw"
        return True, self.trajectory_buffer

    def _check(self, buf, strict: bool):
        """Return None if `buf` is a valid free-flight track, else the rejection reason.

        Tolerates a few bad points (e.g. a mismatched stereo pair): the worst points are dropped
        one at a time (up to ~20 %) before judging.
        strict=True is the slow path for tracks that are not clearly approaching the cameras.
        """
        c = self.cfg
        g = self.g
        t_all = np.array([p["timestamp"] for p in buf])
        t_all = t_all - t_all[-1]
        x_all = np.array([p["X"] for p in buf])
        y_all = np.array([p["Y"] for p in buf])
        z_all = np.array([p["Z"] for p in buf])
        zadj_all = z_all + 0.5 * g * t_all * t_all
        span = t_all[-1] - t_all[0]
        if span < c.min_duration_s:
            return "too short"
        if strict and span < c.free_min_duration_s:
            return f"free-flight needs {c.free_min_duration_s:.2f}s ({span:.2f}s)"

        keep = np.ones(len(t_all), dtype=bool)
        max_drop = max(1, len(t_all) // 5)
        dropped = 0
        while True:
            t = t_all[keep]
            A = np.column_stack([np.ones_like(t), t])
            cx, *_ = np.linalg.lstsq(A, x_all[keep], rcond=None)
            cy, *_ = np.linalg.lstsq(A, y_all[keep], rcond=None)
            cz, *_ = np.linalg.lstsq(A, zadj_all[keep], rcond=None)
            At = np.column_stack([np.ones_like(t_all), t_all])
            rx, ry, rz = x_all - At @ cx, y_all - At @ cy, zadj_all - At @ cz
            xy_rms = float(np.sqrt(np.mean(np.concatenate([rx[keep], ry[keep]]) ** 2)))
            z_rms = float(np.sqrt(np.mean(rz[keep] ** 2)))
            if xy_rms <= c.max_xy_rms and z_rms <= c.max_z_rms:
                break
            if dropped >= max_drop or keep.sum() - 1 < c.min_points:
                if xy_rms > c.max_xy_rms:
                    return f"not straight horizontally ({xy_rms:.3f})"
                return f"not free flight ({z_rms:.3f})"
            worst = np.maximum.reduce([np.abs(rx) / c.max_xy_rms, np.abs(ry) / c.max_xy_rms,
                                       np.abs(rz) / c.max_z_rms])
            worst[~keep] = -1.0
            keep[int(np.argmax(worst))] = False
            dropped += 1

        vx, vy, vz = cx[1], cy[1], cz[1]
        speed = float(np.sqrt(vx * vx + vy * vy + vz * vz))
        if not (c.min_speed <= speed <= c.max_speed):
            return f"speed {speed:.2f}"
        if not strict and c.approach_sign * vy < c.min_approach_speed:
            return "not approaching"

        # Free-fall curvature: the vertical acceleration of the track must look like gravity
        # (hand waves, stationary flickering blobs, or walkers with acc~0 fail this).
        t = t_all[keep]
        dt_span = float(t[-1] - t[0])
        xk, yk, zk = x_all[keep], y_all[keep], z_all[keep]
        net_disp = float(np.sqrt((xk[-1] - xk[0]) ** 2 + (yk[-1] - yk[0]) ** 2 + (zk[-1] - zk[0]) ** 2))
        if net_disp < max(0.14, 0.5 * c.min_speed * dt_span):
            return "stationary jitter"
        if dt_span >= c.curvature_min_duration_s and len(t) >= 4:
            if self._accel_bad(t, zk, strict=strict):
                acc = 2.0 * np.polyfit(t, zk, 2)[0]
                return f"vertical accel {acc:.1f} != -g"
        return None


if __name__ == "__main__":
    ThrowFilter()
    print("ThrowFilter initialized successfully.")
