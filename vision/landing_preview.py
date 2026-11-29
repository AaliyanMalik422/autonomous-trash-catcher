"""Single-camera live object tracking and image-space landing prediction."""
import argparse
import collections
import json
import os
import time

import cv2
import numpy as np

from .cameras import _Source, parse_source
from .stereo_tracker import BlobDetector, DetectorConfig


def predict_intercept(track, catch_y):
    """Fit recent image points and predict their crossing of a horizontal image row."""
    if len(track) < 5:
        return None

    pts = np.asarray(list(track)[-10:], dtype=float)
    t = pts[:, 0] - pts[-1, 0]
    x, y = pts[:, 1], pts[:, 2]

    if t[-1] - t[0] > -0.08 or y[-1] >= catch_y:
        return None

    try:
        px = np.polyfit(t, x, 2)
        py = np.polyfit(t, y, 2)
    except (ValueError, np.linalg.LinAlgError):
        return None

    # Image y increases downwards. Only predict while the object is descending.
    if not np.all(np.isfinite(px)) or not np.all(np.isfinite(py)) or py[1] < 45:
        return None

    a, b, c = py
    if abs(a) < 1e-4:
        if b <= 0:
            return None
        dt = (catch_y - c) / b
    else:
        roots = np.roots([a, b, c - catch_y])
        future = [float(r.real) for r in roots
                  if abs(r.imag) < 1e-5 and 0.02 < r.real <= 1.5]
        if not future:
            return None
        dt = min(future)

    if not 0.02 < dt <= 1.5:
        return None

    future_t = np.linspace(0, dt, 24)
    curve_x = np.polyval(px, future_t)
    curve_y = np.polyval(py, future_t)
    curve = np.column_stack((curve_x, curve_y)).round().astype(int)

    landing_x = int(round(np.polyval(px, dt)))
    return curve, (landing_x, int(catch_y)), dt


def save_flight(flight, save_dir, number):
    if len(flight) < 5:
        return number
    os.makedirs(save_dir, exist_ok=True)
    number += 1
    path = os.path.join(save_dir, f"throw_{number:04d}.json")
    with open(path, "w") as f:
        json.dump(flight, f)
    print(f"[saved] {path} ({len(flight)} points)")
    return number


def run(args):
    source = parse_source(args.source)
    cam = _Source(source, args.width, args.height, 30)
    cfg = DetectorConfig(min_area=args.min_area, max_area=args.max_area)
    detector = BlobDetector(cfg)

    track = collections.deque(maxlen=24)
    trail = collections.deque(maxlen=40)
    flight = []
    flight_was_predicting = False

    os.makedirs(args.save_dir, exist_ok=True)
    saved = len([f for f in os.listdir(args.save_dir) if f.endswith(".json")])
    stamps = collections.deque(maxlen=30)
    last = None
    last_wall = time.monotonic()
    catch_y = args.catch_row if args.catch_row >= 0 else int(args.height * 0.90)

    try:
        while True:
            items = [i for i in cam.snapshot() if i[2] > getattr(run, "seq", -1)]

            if not items:
                blank = np.zeros((args.height, args.width, 3), np.uint8)
                msg = "NO VIDEO - reconnecting..." if time.monotonic() - last_wall > 1 else "waiting..."
                cv2.putText(blank, msg, (20, args.height // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                cv2.imshow("live landing prediction", blank)
                if cv2.waitKey(10) & 0xFF == ord("q"):
                    break
                continue

            for t, frame, seq in items:
                run.seq = seq
                last_wall = time.monotonic()
                stamps.append(t)
                fps = ((len(stamps) - 1) / (stamps[-1] - stamps[0])
                       if len(stamps) >= 5 else 0.0)

                # Finish a track after the object has disappeared for 0.35 seconds.
                if flight and t - flight[-1][0] > 0.35:
                    if flight_was_predicting:
                        saved = save_flight(flight, args.save_dir, saved)
                    flight = []
                    flight_was_predicting = False

                if track and t - track[-1][0] > 0.35:
                    track.clear()
                    trail.clear()
                    last = None

                result = detector.detect(frame, last)
                vis = frame.copy()
                status = "SEARCHING"

                if result is not None:
                    cx, cy, area = result

                    # Light exponential smoothing reduces centroid jitter without
                    # adding a large delay to a fast-moving object.
                    if track and 0 < t - track[-1][0] < 0.15:
                        cx = 0.70 * cx + 0.30 * track[-1][1]
                        cy = 0.70 * cy + 0.30 * track[-1][2]

                    last = (cx, cy)
                    track.append((t, cx, cy))
                    trail.append((int(cx), int(cy)))
                    flight.append([float(t), float(cx), float(cy), float(area)])

                    status = "TRACKING"
                    prediction = predict_intercept(track, catch_y)

                    if prediction is not None:
                        curve, landing, dt = prediction
                        flight_was_predicting = True
                        status = "PREDICTING"

                        cv2.polylines(vis, [curve.reshape(-1, 1, 2)],
                                      False, (0, 255, 255), 2)
                        cv2.circle(vis, landing, 10, (0, 0, 255), 2)
                        cv2.drawMarker(vis, landing, (0, 0, 255),
                                       cv2.MARKER_CROSS, 18, 2)
                        cv2.putText(vis, f"predicted x={landing[0]} px, {dt:.2f}s",
                                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.55, (0, 0, 255), 2)

                    cv2.circle(vis, (int(cx), int(cy)), 9, (0, 255, 0), 2)
                    cv2.putText(vis, f"{status} area={area:.0f}px",
                                (int(cx) + 12, int(cy) - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

                else:
                    last = None
                    status = "SEARCHING"

                # Always show the measured trail, even before a prediction is possible.
                if len(trail) >= 2:
                    points = np.asarray(trail, dtype=np.int32).reshape(-1, 1, 2)
                    cv2.polylines(vis, [points], False, (255, 200, 0), 2)

                cv2.line(vis, (0, catch_y), (args.width - 1, catch_y),
                         (255, 0, 255), 1)
                cv2.putText(vis, "IMAGE CATCH LINE", (10, catch_y - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 1)
                cv2.putText(vis, f"{status}   {fps:.0f} FPS",
                            (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                            0.65, (0, 255, 0), 2)

                bg = detector.bg.getBackgroundImage()
                if bg is not None:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    fg = cv2.absdiff(gray, bg)
                    _, fg = cv2.threshold(fg, 25, 255, cv2.THRESH_BINARY)
                    panel = np.hstack((vis, cv2.cvtColor(fg, cv2.COLOR_GRAY2BGR)))
                else:
                    panel = vis

                cv2.imshow("live landing prediction", panel)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                detector = BlobDetector(cfg)
                track.clear()
                trail.clear()
                flight = []
                flight_was_predicting = False
                last = None

    finally:
        cam.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--min-area", type=float, default=60)
    parser.add_argument("--max-area", type=float, default=2500)
    parser.add_argument("--catch-row", type=int, default=-1,
                        help="image row for catching line; default is 90%% of image height")
    parser.add_argument("--save-dir", default="logs/real_throws")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
