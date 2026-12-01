"""How fast is YOLO on THIS laptop? (ThinkBook 14 G8 IAL = Intel Core Ultra, no NVIDIA GPU.)

    python -m tools.bench_yolo                 # CPU PyTorch, then OpenVINO if it can be exported
    python -m tools.bench_yolo --imgsz 320 --runs 60

Needs: pip install ultralytics   (and, for the fast path: pip install openvino)
Prints ms per stereo PAIR (2 images, batch of 2) because that is what the person masker runs, and
whether that fits in one frame period at 30 / 60 fps. Also times the OpenCV blob detector for scale.
"""
import argparse
import os
import time

import numpy as np


def _time(fn, runs, warm=5):
    for _ in range(warm):
        fn()
    t = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        t.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(t)), float(np.percentile(t, 95))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--imgsz", type=int, default=256)
    ap.add_argument("--runs", type=int, default=40)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    pair = [rng.integers(0, 255, (480, 640, 3), dtype=np.uint8) for _ in range(2)]

    from vision.stereo_tracker import BlobDetector
    det = BlobDetector()
    for _ in range(20):
        det.detect_candidates(pair[0])
    m, p95 = _time(lambda: (det.detect_candidates(pair[0]), det.detect_candidates(pair[1])), a.runs)
    print(f"OpenCV blob detector, 1 stereo pair @640x480 : {m:6.1f} ms (p95 {p95:.1f})")

    try:
        from ultralytics import YOLO
    except ImportError:
        raise SystemExit("ultralytics not installed: pip install ultralytics")

    def report(name, model):
        m, p95 = _time(lambda: model.predict(pair, imgsz=a.imgsz, classes=[0], verbose=False), a.runs)
        print(f"YOLO {name:<10} imgsz={a.imgsz}, pair : {m:6.1f} ms (p95 {p95:.1f})  "
              f"-> max {1000.0 / m:5.1f} pairs/s")
        return m

    base = report("PyTorch", YOLO(a.model))
    ov_dir = os.path.splitext(a.model)[0] + "_openvino_model"
    try:
        if not os.path.isdir(ov_dir):
            YOLO(a.model).export(format="openvino", imgsz=a.imgsz, half=False)
        ov = report("OpenVINO", YOLO(ov_dir, task="detect"))
        print(f"\nOpenVINO is {base / ov:.1f}x the PyTorch speed. Use it with:  --person-model {ov_dir}")
    except Exception as exc:       # export needs the openvino package
        print(f"\nOpenVINO export/run failed ({exc}). Try: pip install openvino")
    print("\nRule of thumb: the masker runs in a background thread, so it only has to keep up with"
          "\nthe thrower moving (~10-15 pairs/s is plenty); it must NOT steal CPU from the 30/60 fps tracker.")


if __name__ == "__main__":
    main()
