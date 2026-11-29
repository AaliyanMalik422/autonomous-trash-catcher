"""Stereo calibration with a printed checkerboard.

    python -m vision.calibrate_stereo capture --left 0 --right 1 --out calib_images
        SPACE = save a pair (only when the board is found in BOTH views), q = quit.
        Take 20-30 pairs: board near/far, tilted, covering the whole image, held still.
    python -m vision.calibrate_stereo solve --images calib_images --cols 9 --rows 6 \
            --square 0.025 --out stereo_calib.npz
        cols/rows = number of INNER corners; square = square side in metres.
Prints the reprojection RMS (aim < 0.6 px) and the baseline (check against a ruler).
"""
import argparse
import glob
import os

import cv2
import numpy as np

from .stereo_tracker import StereoCalibration


def capture(a):
    from .cameras import StereoCameras
    from trajectory.robot_config import load_settings
    st = load_settings()
    a.left = a.left or st.left
    a.right = a.right or st.right
    if "PHONE" in str(a.left) + str(a.right):
        raise SystemExit("Edit config/robot.json first: put the real stream URLs in left/right.")
    os.makedirs(a.out, exist_ok=True)
    cams = StereoCameras(a.left, a.right, st.width, st.height, st.fps, swap=st.swap,
                         max_skew_s=0.05)   # hold the board still while saving
    n, seq = 0, -1
    pattern = (a.cols, a.rows)
    rotate_180 = bool(getattr(a, "rotate_180", False))
    while True:
        r = cams.read(seq)
        if r is None:
            continue
        _, L, R, seq = r
        if rotate_180:
            L = cv2.rotate(L, cv2.ROTATE_180)
            R = cv2.rotate(R, cv2.ROTATE_180)
        fl, _ = cv2.findChessboardCorners(cv2.cvtColor(L, cv2.COLOR_BGR2GRAY), pattern,
                                          cv2.CALIB_CB_FAST_CHECK)
        fr, _ = cv2.findChessboardCorners(cv2.cvtColor(R, cv2.COLOR_BGR2GRAY), pattern,
                                          cv2.CALIB_CB_FAST_CHECK)
        vis = np.hstack([L, R]).copy()
        cv2.putText(vis, f"pairs {n}  L:{'OK' if fl else '--'} R:{'OK' if fr else '--'}  SPACE=save r=rotate q=quit",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0) if fl and fr else (0, 0, 255), 2)
        cv2.imshow("stereo calibration", vis)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord("r"):
            rotate_180 = not rotate_180
            print(f"[calibrate] Frame rotation 180 toggled: {'ON' if rotate_180 else 'OFF'}")
        if k == ord(" ") and fl and fr:
            cv2.imwrite(os.path.join(a.out, f"left_{n:02d}.png"), L)
            cv2.imwrite(os.path.join(a.out, f"right_{n:02d}.png"), R)
            n += 1
    cams.release()
    cv2.destroyAllWindows()


def solve(a):
    pattern = (a.cols, a.rows)
    objp = np.zeros((a.cols * a.rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:a.cols, 0:a.rows].T.reshape(-1, 2) * a.square
    lf = sorted(glob.glob(os.path.join(a.images, "left_*.png")))
    rf = sorted(glob.glob(os.path.join(a.images, "right_*.png")))
    obj, pl, pr, size = [], [], [], None
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-4)
    for fl, fr in zip(lf, rf):
        L = cv2.imread(fl, cv2.IMREAD_GRAYSCALE)
        R = cv2.imread(fr, cv2.IMREAD_GRAYSCALE)
        size = L.shape[::-1]
        okl, cl = cv2.findChessboardCorners(L, pattern)
        okr, cr = cv2.findChessboardCorners(R, pattern)
        if okl and okr:
            obj.append(objp)
            pl.append(cv2.cornerSubPix(L, cl, (11, 11), (-1, -1), crit))
            pr.append(cv2.cornerSubPix(R, cr, (11, 11), (-1, -1), crit))
    if len(obj) < 10:
        raise SystemExit(f"Only {len(obj)} usable pairs; need >= 10 (20-30 recommended)")
    K_init = np.array([[550.0, 0.0, size[0] * 0.5],
                       [0.0, 550.0, size[1] * 0.5],
                       [0.0, 0.0, 1.0]])
    cam_flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT
                 | cv2.CALIB_FIX_ASPECT_RATIO | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3)
    _, K1, D1, _, _ = cv2.calibrateCamera(obj, pl, size, K_init.copy(), None, flags=cam_flags)[:5]
    _, K2, D2, _, _ = cv2.calibrateCamera(obj, pr, size, K_init.copy(), None, flags=cam_flags)[:5]
    rms, K1, D1, K2, D2, R, T, _, _ = cv2.stereoCalibrate(
        obj, pl, pr, K1, D1, K2, D2, size, flags=cv2.CALIB_FIX_INTRINSIC, criteria=crit)
    drop_limit = max(0, min(getattr(a, "prune", 0), len(obj) - 10))
    if drop_limit > 0:
        keep = list(range(len(obj)))
        for _ in range(drop_limit):
            if rms <= getattr(a, "target_rms", 0.6):
                break
            best_pos, best_rms = None, rms
            for pos in range(len(keep)):
                sub = [keep[j] for j in range(len(keep)) if j != pos]
                r_sub = cv2.stereoCalibrate(
                    [obj[i] for i in sub], [pl[i] for i in sub], [pr[i] for i in sub],
                    K1, D1, K2, D2, size, flags=cv2.CALIB_FIX_INTRINSIC, criteria=crit)[0]
                if r_sub < best_rms:
                    best_rms, best_pos = r_sub, pos
            if best_pos is None:
                break
            keep.pop(best_pos)
            obj = [obj[i] for i in keep]
            pl = [pl[i] for i in keep]
            pr = [pr[i] for i in keep]
            keep = list(range(len(obj)))
            _, K1, D1, _, _ = cv2.calibrateCamera(obj, pl, size, K_init.copy(), None, flags=cam_flags)[:5]
            _, K2, D2, _, _ = cv2.calibrateCamera(obj, pr, size, K_init.copy(), None, flags=cam_flags)[:5]
            rms, K1, D1, K2, D2, R, T, _, _ = cv2.stereoCalibrate(
                obj, pl, pr, K1, D1, K2, D2, size, flags=cv2.CALIB_FIX_INTRINSIC, criteria=crit)
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
        K1, D1, K2, D2, size, R, T, alpha=getattr(a, "alpha", 0.5))
    m1 = cv2.initUndistortRectifyMap(K1, D1, R1, P1, size, cv2.CV_16SC2)
    m2 = cv2.initUndistortRectifyMap(K2, D2, R2, P2, size, cv2.CV_16SC2)
    cal = StereoCalibration(size, P1, P2, m1, m2)
    cal.save(a.out)
    print(f"{len(obj)} pairs | stereo RMS {rms:.3f} px | baseline {cal.baseline*100:.1f} cm | "
          f"focal {cal.focal:.0f} px -> saved {a.out}")
    if rms > 1.0:
        print("WARNING: RMS > 1 px. Retake pairs: board flatter, sharper, more pose variety.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    c.add_argument("--left")
    c.add_argument("--right")
    c.add_argument("--cols", type=int, default=9)
    c.add_argument("--rows", type=int, default=6)
    c.add_argument("--out", default="calib_images")
    c.add_argument("--rotate-180", action="store_true", help="rotate captured frames 180 deg")
    s = sub.add_parser("solve")
    s.add_argument("--images", default="calib_images")
    s.add_argument("--cols", type=int, default=9)
    s.add_argument("--rows", type=int, default=6)
    s.add_argument("--square", type=float, default=0.025)
    s.add_argument("--out", default="stereo_calib.npz")
    s.add_argument("--prune", type=int, default=0,
                   help="drop up to N worst outlier pairs while stereo RMS > target_rms")
    s.add_argument("--target-rms", type=float, default=0.6)
    s.add_argument("--alpha", type=float, default=0.5,
                   help="stereoRectify free-scaling parameter (0=cropped zoom, 0.5..1.0=wider FOV)")
    args = ap.parse_args()
    capture(args) if args.cmd == "capture" else solve(args)
