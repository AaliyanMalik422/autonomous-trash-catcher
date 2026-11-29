import cv2
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
LEFT_DEV, RIGHT_DEV = "/dev/video10", "/dev/video11"
PATTERN = (9, 6)  # inner corners; display pattern is 10 x 7 squares


def monitor_geometry():
    out = subprocess.check_output(["xrandr", "--current"], text=True, stderr=subprocess.STDOUT)
    lines = out.splitlines()
    candidates = [x for x in lines if " connected primary " in x]
    if not candidates:
        candidates = [x for x in lines if re.search(r"\beDP-\S* connected\b", x)]
    if not candidates:
        candidates = [x for x in lines if re.search(r" connected\b", x)]
    if not candidates:
        raise RuntimeError("xrandr did not identify an active display.")
    line = candidates[0]
    mode = re.search(r"(\d+)x(\d+)\+\d+\+\d+", line)
    if not mode:
        raise RuntimeError("Could not read the active display resolution from xrandr: " + line)
    w, h = int(mode.group(1)), int(mode.group(2))
    mm = re.search(r"(\d+)mm x (\d+)mm", line)
    if mm:
        width_mm, height_mm = float(mm.group(1)), float(mm.group(2))
        source = "display EDID"
    else:
        # ThinkPad T480s internal panel is 14-inch, 16:9; used only if EDID omits mm.
        if "eDP" not in line:
            raise RuntimeError("Display physical dimensions are missing from EDID; use the laptop's internal display.")
        width_mm, height_mm = 309.0, 174.0
        source = "ThinkPad T480s 14-inch panel estimate"
    return w, h, width_mm, height_mm, source


def open_cam(dev):
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(dev)
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV cannot open {dev}. Check /tmp/infinix-camera.log and /tmp/redmi-camera.log")
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    deadline = time.monotonic() + 8
    frame = None
    while time.monotonic() < deadline:
        ok, frame = cap.read()
        if ok and frame is not None:
            return cap, frame
        time.sleep(0.1)
    cap.release()
    raise RuntimeError(f"OpenCV opened {dev} but received no frames. scrcpy/V4L2 stream is not flowing.")


def find_board(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if hasattr(cv2, "findChessboardCornersSB"):
        flags = cv2.CALIB_CB_NORMALIZE_IMAGE
        found, corners = cv2.findChessboardCornersSB(gray, PATTERN, flags=flags)
        if found:
            return True, corners
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    return cv2.findChessboardCorners(gray, PATTERN, flags)


def main():
    W, H, screen_w_mm, screen_h_mm, size_source = monitor_geometry()
    square_px = int(min((W - 60) // 10, (H - 150) // 7))
    if square_px < 55:
        raise RuntimeError(f"Display resolution {W}x{H} is too small for a reliable screen target.")
    square_m = (square_px * screen_w_mm / W) / 1000.0
    board_w, board_h = 10 * square_px, 7 * square_px
    x0 = (W - board_w) // 2
    y0 = max(10, (H - 110 - board_h) // 2)
    canvas = np.full((H, W, 3), 90, np.uint8)
    for row in range(7):
        for col in range(10):
            value = 255 if (row + col) % 2 else 0
            canvas[y0 + row*square_px:y0 + (row+1)*square_px,
                   x0 + col*square_px:x0 + (col+1)*square_px] = value
    print(f"Display: {W}x{H}, physical width {screen_w_mm:.0f} mm ({size_source})")
    print(f"On-screen checkerboard: 10x7 squares, {square_px}px each = {square_m*1000:.2f} mm per square")
    print("This uses the laptop screen as a flat calibration target; keep screen brightness high and fixed.")

    left, first_l = open_cam(LEFT_DEV)
    right, first_r = open_cam(RIGHT_DEV)
    if first_l.shape[:2] != first_r.shape[:2]:
        left.release(); right.release()
        raise RuntimeError(f"Camera resolutions differ: {first_l.shape[1::-1]} vs {first_r.shape[1::-1]}")
    image_h, image_w = first_l.shape[:2]
    print(f"Both real camera streams opened in OpenCV at {image_w}x{image_h}.")

    folder = Path("calib_images_screen_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    folder.mkdir(parents=True, exist_ok=False)
    count = 0
    status = "Aim BOTH rear cameras at the whole board. Click this window; SPACE captures a valid pair."
    win = "Autonomous Trash Catcher - Screen Stereo Calibration"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    try:
        while count < 20:
            display = canvas.copy()
            cv2.putText(display, f"STEREO CALIBRATION  |  valid pairs: {count}/20",
                        (20, H-70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2, cv2.LINE_AA)
            cv2.putText(display, status[:140], (20, H-35), cv2.FONT_HERSHEY_SIMPLEX,
                        0.52, (255,255,255), 1, cv2.LINE_AA)
            cv2.imshow(win, display)
            key = cv2.waitKey(30) & 0xFF
            if key in (ord('q'), 27):
                break
            if key != 32:
                continue
            # Drain a couple of buffered frames; board must remain still during capture.
            left.grab(); right.grab()
            ok_l, L = left.read()
            ok_r, R = right.read()
            if not ok_l or not ok_r or L is None or R is None:
                status = "No frame from one camera; check its USB stream. Pair NOT saved."
                continue
            if L.shape != R.shape:
                status = "Left/right frame sizes differ; pair NOT saved."
                continue
            fl, _ = find_board(L)
            fr, _ = find_board(R)
            if not (fl and fr):
                status = f"Board corners: Infinix={'OK' if fl else 'NOT FOUND'}, Redmi={'OK' if fr else 'NOT FOUND'}; pair NOT saved."
                continue
            cv2.imwrite(str(folder / f"left_{count:02d}.png"), L)
            cv2.imwrite(str(folder / f"right_{count:02d}.png"), R)
            count += 1
            status = f"SAVED {count}/20. Move BOTH phones together to a new angle/distance; do NOT change their spacing."
            print(status, flush=True)
    finally:
        left.release(); right.release()
        cv2.destroyAllWindows()

    if count < 10:
        raise RuntimeError(f"Only {count} valid pairs captured; at least 10 are required. Target is 20.")
    print(f"Solving stereo calibration from {count} valid pairs...")
    cfg_path = Path("config/robot.json")
    with cfg_path.open() as f:
        cfg = json.load(f)
    cfg.update(left=LEFT_DEV, right=RIGHT_DEV, fps=15, width=image_w, height=image_h,
               calib="stereo_calib.npz", rig="rig.json")
    with cfg_path.open("w") as f:
        json.dump(cfg, f, indent=2)
    solve = subprocess.run([
        sys.executable, "-m", "vision.calibrate_stereo", "solve",
        "--images", str(folder), "--cols", "9", "--rows", "6",
        "--square", f"{square_m:.9f}", "--out", "stereo_calib.npz"
    ])
    if solve.returncode != 0 or not Path("stereo_calib.npz").exists():
        raise RuntimeError("Stereo solver failed. Check pair quality and left/right phone order.")

    print("\n=== FULL SYNTHETIC STEREO-TO-LANDING TEST ===")
    sim = subprocess.run([sys.executable, "main.py", "--sim-vision"])
    if sim.returncode != 0:
        raise RuntimeError("Synthetic end-to-end trajectory test failed; do not mark the software phase passed.")

    print("\n=== CAMERA-TO-FLOOR POSE ===")
    print("Use measured values if possible. Defaults are provisional, not final robot calibration.")
    h_text = input("Rear lens height above floor in metres [1.00 provisional]: ").strip()
    p_text = input("Downward camera pitch in degrees [0.0 if level]: ").strip()
    cam_h = float(h_text) if h_text else 1.0
    pitch = float(p_text) if p_text else 0.0
    rig = {"cam_height_m": cam_h, "pitch_deg": pitch, "yaw_deg": 0.0,
           "cam_x_m": 0.0, "cam_y_m": 0.0}
    with open("rig.json", "w") as f:
        json.dump(rig, f, indent=2)

    print("\n=== CAMERA SYNC ===")
    print("Point both cameras at the same stable scene. Wave a hand/object sharply across BOTH views for 6 seconds.")
    sync = subprocess.run([
        sys.executable, "-m", "vision.sync_tool", "--left", LEFT_DEV,
        "--right", RIGHT_DEV, "--seconds", "6", "--fps", "15"
    ], text=True, capture_output=True)
    print(sync.stdout)
    if sync.stderr:
        print(sync.stderr)
    match = re.search(r"offset\s*=\s*([+-]?[0-9.]+)\s*ms", sync.stdout)
    if sync.returncode == 0 and match:
        cfg["right_offset_ms"] = float(match.group(1))
        with cfg_path.open("w") as f:
            json.dump(cfg, f, indent=2)
        print(f"Camera sync offset saved: {cfg['right_offset_ms']:+.1f} ms")
    else:
        print("SYNC NOT PASSED: leaving offset at its current config value; moving-object depth may be inaccurate.")

    print("\n=== REAL PHONE-CAMERA DRY RUN ===")
    print("Keep the two phones rigidly together and point them at a STATIC background.")
    print("Move/throw a small object across BOTH views several times. Press q in the preview to finish.")
    print("DRY RUN is enabled: no ESP32 connection and no robot movement.")
    live = subprocess.run([
        sys.executable, "main.py", "--live", "--dry-run", "--show", "--log-throws"
    ])
    print("\n=== SESSION OUTPUTS ===")
    print("Stereo calibration: stereo_calib.npz")
    print("Camera pose: rig.json (provisional unless measured)")
    print("Camera settings: config/robot.json")
    print("Throw/prediction log, if any objects were tracked: logs/throws.csv")
    if live.returncode != 0:
        print("Live camera dry-run did not complete cleanly; inspect the error above.")
    else:
        print("Live camera dry-run exited normally.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        sys.exit(130)
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        sys.exit(1)
