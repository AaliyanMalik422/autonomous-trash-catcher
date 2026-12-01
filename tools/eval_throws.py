"""Offline Monte-Carlo check of the filter + predictor + engine (no hardware).

Generates noisy 3D packets for several throw styles (including vertical, sideways,
away-from-camera and a drag-affected "tissue") and reports, per style, how often the
engine sends a robot target and how far that target is from the true landing point.

    python -m tools.eval_throws --n 200 --fps 30 --noise 0.02
"""
import argparse
import numpy as np

from trajectory.config import Config
from trajectory.pipeline import TrajectoryEngine


def _packets(rng, fps, noise, p0, v0, vt=None, g=9.81, rim=0.24):
    """Integrate a throw (optional quadratic drag with terminal speed vt), sample at fps."""
    dt_sim, t = 0.001, 0.0
    p, v = np.array(p0, float), np.array(v0, float)
    k = 0.0 if vt is None else g / (vt * vt)
    out, next_s, landing = [], 0.0, None
    while t < 3.0 and p[2] > 0.0:
        if t >= next_s:
            n = rng.normal(0, noise, 3)
            out.append({"timestamp": round(t, 4), "detected": True,
                        "X": p[0] + n[0], "Y": p[1] + n[1], "Z": p[2] + n[2],
                        "blob_area": float(rng.uniform(150, 400)), "detection_confidence": 1.0})
            next_s += 1.0 / fps
        a = np.array([0, 0, -g]) - k * np.linalg.norm(v) * v
        v += a * dt_sim
        p += v * dt_sim
        t += dt_sim
        if landing is None and p[2] <= rim and v[2] < 0:
            landing = (p[0], p[1], t)
    return out, landing


def make_throw(kind, rng, home, fps, noise):
    hx, hy = home
    lx, ly = hx + rng.uniform(-0.5, 0.5), hy + rng.uniform(-0.5, 0.5)   # aim point inside reach
    if kind == "toward":
        p0 = (hx + rng.uniform(-0.8, 0.8), rng.uniform(2.4, 3.4), rng.uniform(1.0, 1.6))
        vz = rng.uniform(1.5, 3.0); vt = None
    elif kind == "vertical":
        p0 = (lx, ly, rng.uniform(1.0, 1.4)); vz = rng.uniform(2.5, 4.0); vt = None
    elif kind == "sideways":
        p0 = (hx + rng.choice([-1, 1]) * rng.uniform(1.2, 1.7), ly + rng.uniform(-0.1, 0.1), rng.uniform(1.0, 1.5))
        vz = rng.uniform(1.5, 3.0); vt = None
    elif kind == "away":
        p0 = (hx + rng.uniform(-0.5, 0.5), rng.uniform(0.35, 0.6), rng.uniform(1.0, 1.5))
        vz = rng.uniform(1.5, 3.0); vt = None
    elif kind == "tissue_vertical":
        p0 = (lx, ly, rng.uniform(1.0, 1.4)); vz = rng.uniform(2.0, 3.5); vt = 1.8
    else:
        raise ValueError(kind)
    a = 0.5 * 9.81
    t_land = (vz + np.sqrt(vz ** 2 + 4 * a * (p0[2] - 0.24))) / (2 * a)
    v0 = ((lx - p0[0]) / t_land, (ly - p0[1]) / t_land, vz)
    if kind == "tissue_vertical":
        v0 = (rng.uniform(-0.15, 0.15), rng.uniform(-0.15, 0.15), vz)
    return _packets(rng, fps, noise, p0, v0, vt)


def run(n=200, fps=30, noise=0.02, seed=1, home=(0.0, 0.69), cfg_factory=Config):
    rng = np.random.default_rng(seed)
    rows = {}
    for kind in ("toward", "vertical", "sideways", "away", "tissue_vertical"):
        sent = good = 0
        errs, lead = [], []
        for _ in range(n):
            pk, land = make_throw(kind, rng, home, fps, noise)
            if land is None:
                continue
            cfg = cfg_factory()
            cfg.engine.home_x, cfg.engine.home_y = home
            eng = TrajectoryEngine(cfg)
            first = last = None
            for p in pk:
                c = eng.update(p)
                if c is not None and c.kind == "target":
                    if first is None:
                        first = (c, p["timestamp"])
                    last = c
                if c is not None and c.kind == "home":
                    break
            if first is None:
                continue
            _, t_cmd = first
            c = last          # final refined target before the object lands
            sent += 1
            e = float(np.hypot(c.x + home[0] - land[0], c.y + home[1] - land[1]))
            errs.append(e)
            lead.append(land[2] - t_cmd)
            good += e < 0.12 and not c.clamped
        rows[kind] = (sent / n, good / n, np.median(errs) if errs else float("nan"),
                      np.median(lead) if lead else float("nan"))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--noise", type=float, default=0.02, help="3D measurement noise (m, 1-sigma)")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    print(f"fps={a.fps} noise={a.noise*100:.1f} cm n={a.n}")
    print("Prediction-only check: target accuracy and simulated lead are not physical catches.")
    print(f"{'throw':<16}{'reacts':>8}{'target<12cm':>13}{'median err':>12}{'lead time':>11}")
    for k, (s, g, e, l) in run(a.n, a.fps, a.noise, a.seed).items():
        print(f"{k:<16}{s*100:7.0f}%{g*100:12.0f}%{e*100:10.1f}cm{l:9.2f}s")
