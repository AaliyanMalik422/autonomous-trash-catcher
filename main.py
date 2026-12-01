#!/usr/bin/env python3
"""Autonomous trash-catching robot: end-to-end orchestrator.

    USB cameras -> StereoTracker (vision/) -> TrajectoryEngine (trajectory/) -> ESP32 Wi-Fi UDP -> skid-steer robot

Modes
    python main.py --sim                       # synthetic throws -> engine, no hardware (dry-run)
    python main.py --sim --realtime            # explicitly replay synthetic throws to the REAL robot
    python main.py --sim-vision                # synthetic stereo IMAGES through the full vision path
    python main.py --live --calib stereo_calib.npz --rig rig.json
    python main.py --live ... --dry-run        # real cameras, print commands instead of driving
    python main.py --replay logs/throw_0001.json   # re-run a recorded throw through the engine

Useful flags: --correction calibration.json (landing correction), --show (camera preview),
              --log-throws (append predictions to logs/throws.csv for calibration).
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from trajectory.calibration import LandingCorrection, ThrowLogger
from trajectory.config import Config
from trajectory.mock_vision import MockStereoCamera
from trajectory.pipeline import ACTIVE, IDLE, TrajectoryEngine
from trajectory.robot_config import DEFAULT_PATH, load_settings


# --------------------------------------------------------------------- helpers
class Recorder:
    """Saves the raw packets of every tracked throw so it can be replayed/debugged offline."""

    def __init__(self, folder="logs", preroll=12):
        self.folder, self.preroll = folder, preroll
        os.makedirs(folder, exist_ok=True)
        self.ring, self.cur, self.n = [], None, 0
        existing = [f for f in os.listdir(folder) if f.startswith("throw_") and f.endswith(".json")]
        self.n = len(existing)

    def feed(self, pkt, state):
        if state == IDLE:
            if self.cur is not None:
                self.cur = None
            self.ring.append(pkt)
            self.ring = self.ring[-self.preroll:]
            return
        if self.cur is None:
            self.cur = list(self.ring)
        self.cur.append(pkt)

    def finish(self):
        if self.cur and len(self.cur) > self.preroll + 3:
            self.n += 1
            path = os.path.join(self.folder, f"throw_{self.n:04d}.json")
            with open(path, "w") as f:
                json.dump(self.cur, f)
            print(f"[rec] saved {path} ({len(self.cur)} packets)")
        self.cur, self.ring = None, []


def build_engine(a):
    cfg = Config()
    cfg.engine.home_x, cfg.engine.home_y = a.home_x, a.home_y
    if getattr(a, "latency_s", None) is not None:
        cfg.engine.latency_s = a.latency_s
    if a.correction and os.path.exists(a.correction):
        corr = LandingCorrection.load(a.correction)
        print(f"[init] landing correction loaded from {a.correction}")
    else:
        corr = LandingCorrection()
    logger = ThrowLogger(a.throw_log) if a.log_throws else None
    return TrajectoryEngine(cfg, corr, logger)


def dispatch(cmd, link, verbose=True):
    if cmd is None:
        return
    if cmd.kind == "target":
        link.send_target(cmd.x, cmd.y)
        if verbose:
            print(f"[cmd] target x={cmd.x:+.3f} y={cmd.y:+.3f} ttl={cmd.ttl:.2f}s "
                  f"sigma={cmd.sigma*100:.1f}cm")
    elif cmd.kind == "home":
        link.home()
        if verbose:
            print("[cmd] home")
    elif cmd.kind == "stop":
        link.stop()


def make_link(a, force_dry_run=False):
    """Create the skid-steer UDP link.

    Simulations are dry-run by default. Only --realtime explicitly permits
    synthetic/replayed commands to reach the physical robot.
    """
    from trajectory.esp32_wifi_link import ESP32WifiLink
    return ESP32WifiLink(ip=getattr(a, "wifi_ip", "192.168.4.1"),
                         port=getattr(a, "wifi_port", 4210),
                         dry_run=a.dry_run or force_dry_run,
                         verbose=getattr(a, "verbose", False),
                         min_interval_s=0.02 if a.realtime else 0.0)


# ----------------------------------------------------------------------- modes
def run_packets(packets, eng, link, realtime=False, quiet=False):
    t0 = time.monotonic()
    base = packets[0]["timestamp"]
    for p in packets:
        if realtime:
            wait = (p["timestamp"] - base) - (time.monotonic() - t0)
            if wait > 0:
                time.sleep(wait)
        dispatch(eng.update(p), link, not quiet)
    # let the engine finish the episode (hold, then go home)
    t_end = packets[-1]["timestamp"]
    for k in range(1, 400):
        c = eng.tick(t_end + k * 0.01)
        if c is not None:
            if realtime:
                wait = (t_end + k * 0.01 - base) - (time.monotonic() - t0)
                if wait > 0:
                    time.sleep(wait)
            dispatch(c, link, not quiet)
            if realtime and c.kind == "home":
                time.sleep(1.0)
                link.home()
                time.sleep(1.5)
            break


def mode_sim(a):
    eng = build_engine(a)
    link = make_link(a, force_dry_run=not a.realtime)
    if a.realtime and not a.dry_run:
        link.ping()
        deadline = time.monotonic() + 1.5
        while link.last_ack is None and time.monotonic() < deadline:
            time.sleep(0.02)
        if link.last_ack is None or link.last_ack[0] != "PING":
            link.close()
            raise SystemExit("No <ACK,PING> from the skid-steer ESP32. Connect to Trashy Wi-Fi first.")
        link.zero()
        time.sleep(0.2)
    t = 0.0
    try:
        for i in range(a.n):
            cam = MockStereoCamera(fps=a.fps, noise_std_meters=a.noise, seed=a.seed + i, t0=t)
            pk, tl = cam.random_throw(home=(eng.cfg.engine.home_x, eng.cfg.engine.home_y))
            print(f"\n=== throw {i+1}: true landing X={tl['X_land']:+.3f} Y={tl['Y_land']:+.3f} "
                  f"(robot frame {tl['X_land']-eng.cfg.engine.home_x:+.3f}, {tl['Y_land']-eng.cfg.engine.home_y:+.3f})")
            run_packets(pk, eng, link, realtime=a.realtime)
            t = pk[-1]["timestamp"] + 5.0
            eng.tick(t)
            eng.tick(t + 1)
    finally:
        link.close()


def mode_sim_vision(a):
    from vision.stereo_tracker import StereoTracker
    from vision.synthetic import SyntheticRig
    rig = SyntheticRig(seed=a.seed)
    tr = StereoTracker(rig.calib, rig.rig)
    for i in range(40):
        tr.process(*rig.render(None), t=-1 + i * 0.01)
    eng = build_engine(a)
    link = make_link(a, force_dry_run=True)
    cam = MockStereoCamera(fps=a.fps, noise_std_meters=0.0, seed=a.seed)
    pk, tl = cam.random_throw(home=(eng.cfg.engine.home_x, eng.cfg.engine.home_y))
    print(f"true landing X={tl['X_land']:+.3f} Y={tl['Y_land']:+.3f}")
    pkts, errs = [], []
    for p in pk:
        pkt = tr.process(*rig.render((p["true_X"], p["true_Y"], p["true_Z"])), t=p["timestamp"])
        if pkt["detected"]:
            errs.append(np.linalg.norm([pkt["X"] - p["true_X"], pkt["Y"] - p["true_Y"], pkt["Z"] - p["true_Z"]]))
        pkts.append(pkt)
    print(f"3D tracking error: median {np.median(errs)*100:.1f} cm over {len(errs)}/{len(pk)} frames")
    run_packets(pkts, eng, link)


def mode_replay(a):
    with open(a.replay) as f:
        pk = json.load(f)
    run_packets(pk, build_engine(a), make_link(a, force_dry_run=not a.realtime), realtime=a.realtime)


def mode_live(a):
    import cv2
    from vision.cameras import StereoCameras
    from vision.stereo_tracker import RigGeometry, StereoCalibration, StereoTracker
    for src in (a.left, a.right):
        if "PHONE" in str(src):
            raise SystemExit("Camera sources are still placeholders. Edit config/robot.json "
                             "(or pass --left/--right) with the real stream URLs.")
    if not os.path.exists(a.calib):
        raise SystemExit(f"No stereo calibration at {a.calib}. Run: python -m vision.calibrate_stereo capture / solve "
                         "(see README, phone bring-up step 3).")
    calib = StereoCalibration.load(a.calib)
    if a.rig and os.path.exists(a.rig):
        rig = RigGeometry.load(a.rig)
    else:
        print(f"[warn] {a.rig} not found: using default rig geometry (height 1.0 m, no tilt) - 3D heights will be wrong")
        rig = RigGeometry()
    print(f"[init] cameras {a.left} | {a.right}  {a.fps} fps  offset {a.right_offset_ms} ms  latency {a.latency_s} s")
    tracker = StereoTracker(
        calib, rig, detector_backend=a.detector, yolo_model=a.yolo_model,
        yolo_confidence=a.yolo_confidence, yolo_device=a.yolo_device,
        person_mask=(not a.no_person_mask), person_model=a.person_model,
        det_width=(a.det_width or None),
    )
    eng = build_engine(a)
    rec = Recorder() if a.record else None
    raw_writer = None
    if a.record:
        os.makedirs("logs", exist_ok=True)
        raw_writer = cv2.VideoWriter("logs/live_stereo.mp4", cv2.VideoWriter_fourcc(*"mp4v"),
                                     float(a.fps), (calib.image_size[0] * 2, calib.image_size[1]))
    dbg_counts = {}
    cams = StereoCameras(a.left, a.right, calib.image_size[0], calib.image_size[1], a.fps, a.swap,
                         right_offset_s=a.right_offset_ms / 1000.0)
    link = make_link(a)
    seq, was_active = -1, False
    keepalive_cmd, keepalive_until, last_keepalive_t = None, 0.0, 0.0

    def _track_keepalive(cmd, now):
        nonlocal keepalive_cmd, keepalive_until, last_keepalive_t
        if cmd is None:
            return
        last_keepalive_t = now
        if cmd.kind == "target":
            keepalive_cmd = cmd
            keepalive_until = now + 5.0
        elif cmd.kind == "home":
            keepalive_cmd = cmd
            keepalive_until = now + 6.0
        elif cmd.kind == "stop":
            keepalive_cmd = None
            keepalive_until = 0.0

    def _maybe_keepalive(now):
        nonlocal keepalive_cmd, last_keepalive_t
        if keepalive_cmd is None or now > keepalive_until:
            keepalive_cmd = None
            return
        interval = 0.5 if keepalive_cmd.kind == "home" else 1.0
        if now - last_keepalive_t >= interval:
            dispatch(keepalive_cmd, link, verbose=False)
            last_keepalive_t = now

    try:
        if not a.dry_run:
            link.ping()
            deadline = time.monotonic() + 1.5
            while link.last_ack is None and time.monotonic() < deadline:
                time.sleep(0.02)
            if link.last_ack is None or link.last_ack[0] != "PING":
                raise SystemExit("No <ACK,PING> from the skid-steer ESP32. Check the Trashy Wi-Fi connection; no motion command was sent.")
            print("[init] ESP32 Wi-Fi link verified")
            t_zero = time.monotonic()
            link.zero()
            zero_ok = False
            for attempt in range(2):
                deadline = time.monotonic() + 0.25
                while time.monotonic() < deadline:
                    if link.last_ack is not None and link.last_ack[0] == "ZERO" and link.last_ack[1] >= t_zero:
                        zero_ok = True
                        break
                    time.sleep(0.02)
                if zero_ok:
                    break
                if attempt == 0:
                    t_zero = time.monotonic()
                    link.zero()
            if not zero_ok:
                print("[warn] no <ACK,ZERO> received from ESP32")
        else:
            link.zero()
        print("Learning background... keep the zone empty for ~2 s. Press q (with --show) or Ctrl+C to quit.")
        while True:
            r = cams.read(seq, timeout=0.5)
            now = time.monotonic()
            if r is None:
                eng_cmd = eng.tick(now)
                dispatch(eng_cmd, link)
                _track_keepalive(eng_cmd, now)
                if eng_cmd is None:
                    _maybe_keepalive(now)
                continue
            t, L, R, seq = r
            if raw_writer is not None:
                raw_writer.write(np.hstack([L, R]))
            pkt = tracker.process(L, R, t, *cams.last_times)
            reason = getattr(tracker, "last_debug", {}).get("reason", "?")
            dbg_counts[reason] = dbg_counts.get(reason, 0) + 1
            cmd = eng.update(pkt)
            dispatch(cmd, link)
            _track_keepalive(cmd, now)
            if cmd is None:
                _maybe_keepalive(now)
            if rec:
                rec.feed(pkt, eng.state)
                if was_active and eng.state != ACTIVE:
                    rec.finish()
            was_active = eng.state == ACTIVE
            for line in link.poll():
                if a.verbose:
                    print("[esp32]", line)
            if a.show:
                if L.shape[1] != tracker.det_size[0]:     # preview in detection resolution (matches overlay coords, cheaper)
                    Ls = cv2.resize(L, tracker.det_size, interpolation=cv2.INTER_AREA)
                    Rs = cv2.resize(R, tracker.det_size, interpolation=cv2.INTER_AREA)
                    vis = np.hstack([Ls, Rs])
                else:
                    vis = np.hstack([L, R])
                dbg = getattr(tracker, "last_debug", {})
                w_left = vis.shape[1] // 2
                for x1, y1, x2, y2 in dbg.get("persons_l", ()):
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 120, 0), 1)
                    cv2.putText(vis, "PERSON (ignored)", (x1, max(15, y1 - 4)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 120, 0), 1)
                for x1, y1, x2, y2 in dbg.get("persons_r", ()):
                    cv2.rectangle(vis, (w_left + x1, y1), (w_left + x2, y2), (255, 120, 0), 1)
                if dbg.get("reason") == "ok":
                    cv2.circle(vis, (int(round(dbg["ul"])), int(round(dbg["vl"]))), 10, (0, 255, 0), 2)
                    cv2.circle(vis, (w_left + int(round(dbg["ur"])), int(round(dbg["vr"]))), 10, (0, 255, 0), 2)
                    pos_txt = f"3D=({pkt['X']:+.2f},{pkt['Y']:.2f},{pkt['Z']:.2f})m"
                else:
                    pos_txt = f"det={dbg.get('reason', '?')} L:{dbg.get('n_l', 0)} R:{dbg.get('n_r', 0)}"
                cv2.putText(vis, f"{eng.state} | {pos_txt}", (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0) if pkt["detected"] else (0, 200, 255), 2)
                cv2.putText(vis, f"filt: {eng.filter.last_reason}", (10, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1)
                cv2.imshow("stereo", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        if dbg_counts:
            print("[diag] stereo summary:", dbg_counts)
        if raw_writer is not None:
            raw_writer.release()
            print("[rec] saved logs/live_stereo.mp4")
        tracker.close()
        cams.release()
        link.close()
        cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--sim", action="store_true")
    g.add_argument("--sim-vision", action="store_true")
    g.add_argument("--live", action="store_true")
    g.add_argument("--replay", metavar="JSON")
    ap.add_argument("--wifi-ip", help="skid-steer ESP32 AP IP (default 192.168.4.1)")
    ap.add_argument("--wifi", action="store_true",
                    help="compatibility flag (Wi-Fi UDP is always active in --live)")
    ap.add_argument("--wifi-port", type=int, help="skid-steer UDP port (default 4210)")
    ap.add_argument("--dry-run", action="store_true", help="print commands instead of sending")
    ap.add_argument("--calib")
    ap.add_argument("--rig", help="JSON with cam_height_m, pitch_deg, cam_x_m, cam_y_m")
    ap.add_argument("--correction", help="calibration.json from trajectory.calibration fit")
    ap.add_argument("--left", help="USB index or phone stream URL (http://ip:port/video)")
    ap.add_argument("--right", help="USB index or phone stream URL")
    ap.add_argument("--right-offset-ms", type=float, default=None,
                    help="time offset added to right-camera timestamps (measure with vision.sync_tool)")
    ap.add_argument("--swap", action="store_true", default=None, help="swap left/right camera roles")
    ap.add_argument("--fps", type=int)
    ap.add_argument("--latency-s", type=float, help="camera->decision latency (see vision.latency_test)")
    ap.add_argument("--config", help=f"settings file (default {DEFAULT_PATH})")
    ap.add_argument("--home-x", type=float, help="robot home X in world frame (m)")
    ap.add_argument("--home-y", type=float, help="robot home Y in world frame (m)")
    ap.add_argument("--detector", choices=("yoloe", "blob"), default="blob",
                    help="live detector backend (default: fast class-agnostic motion tracking)")
    ap.add_argument("--yolo-model", default="yoloe-26n-seg.pt")
    ap.add_argument("--yolo-confidence", type=float, default=0.18)
    ap.add_argument("--yolo-device", default="cpu")
    ap.add_argument("--person-model", default="yolov8n.pt",
                    help="pretrained person detector used to ignore passersby in live mode")
    ap.add_argument("--det-width", type=int, default=640,
                    help="run detection on frames shrunk to this width (default 640: all pixel thresholds "
                         "are tuned for 640x480). Use with a 720p/1080p 60 fps stream + a calibration made "
                         "at that full size; 0 = no shrinking")
    ap.add_argument("--no-person-mask", action="store_true",
                    help="disable YOLOv8n person masking in live mode")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--record", action="store_true", help="save raw packets of each throw to logs/")
    ap.add_argument("--log-throws", action="store_true")
    ap.add_argument("--throw-log", default="logs/throws.csv")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--n", type=int, default=3, help="--sim: number of throws")
    ap.add_argument("--noise", type=float, default=0.025)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--realtime", action="store_true")
    a = ap.parse_args()
    st = load_settings(a.config)               # config/robot.json (if present) + defaults
    for name, value in (("left", st.left), ("right", st.right), ("fps", st.fps),
                        ("right_offset_ms", st.right_offset_ms), ("latency_s", st.latency_s),
                        ("home_x", st.home_x), ("home_y", st.home_y), ("calib", st.calib),
                        ("rig", st.rig), ("correction", st.correction), ("swap", st.swap),
                        ("wifi_ip", st.wifi_ip), ("wifi_port", st.wifi_port)):
        if getattr(a, name, None) is None:
            setattr(a, name, value)
    if a.sim:
        mode_sim(a)
    elif a.sim_vision:
        mode_sim_vision(a)
    elif a.replay:
        mode_replay(a)
    else:
        mode_live(a)


if __name__ == "__main__":
    main()
