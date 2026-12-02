# Autonomous Trash-Catching Robot

An end-to-end stereo-vision and embedded robotics system that tracks thrown lightweight trash (e.g., crumpled paper balls) in 3D, predicts the landing point in real time, and drives a 4-wheel skid-steer ESP32 robot to intercept it in an open-top basket before returning home.

> For a deep dive into calibrated parameters, tuning history, and engineering notes, see [IMPLEMENTATION.md](IMPLEMENTATION.md).

> **Exhibition Wi-Fi rollback:** the ESP32 sketch on `main` is restored verbatim
> from `0c8c061`. Upload it, verify the Trashy access point, and run
> `python3 main.py --live --legacy-firmware --log-throws --show` for supervised
> operation. Original firmware uses POS/HOME/STOP; it lacks the newer onboard
> catch deadline and heading telemetry. Keep the floor clear and supervise all
> movement; Python stops pursuit at its deadline. The newer CATCH1 sketch remains
> in commit `cc2ff03` and can still be used with normal live mode.
> Wi-Fi startup is unchanged between versions; rollback does not establish that
> a power or boot failure is resolved.
>
> **Exhibition profile:** 640x480 at 30 FPS, home Y = 0.60 m, measured
> floor-to-rim height = 0.29 m. Start with `CAM_SIZE=640x480 CAM_FPS=30 BITRATE=2M ./start_cameras.sh`.
> Use the original matching 640x480 stereo calibration. Previous empirical landing
> corrections are disabled by default because the rim height changed.
> With `--log-throws`, `logs/live_events.jsonl` records predicted world coordinates,
> robot-relative targets, session metadata and rejected/accepted decisions. The CSV
> remains a prediction log, not a measurement of real landings or successful catches.

---

## System Architecture

```
PHONE CAMERA 1 ─┐
                ├─ USB (scrcpy + v4l2loopback) ─► LAPTOP (main.py)
PHONE CAMERA 2 ─┘   /dev/video10, /dev/video11      ├─ AsyncPersonMasker (YOLOv8n) + BlobDetector
                                                    ├─ Stereo triangulation & async alignment
                                                    └─ ThrowFilter + gravity-constrained Predictor
                                                            │
                                                            │ <CATCH,id,x,y,ms> / <HOME,id> / <ZERO>
                                                            │ Wi-Fi UDP (192.168.4.1:4210)
                                                            ▼
                                                   ESP32 SKID-STEER ROBOT
                                                   ├─ 200 Hz Core 1 closed-loop PI wheel control
                                                   ├─ Quadrature encoder odometry
                                                   └─ Curve-and-drive intercept + home realignment
```

Two completely separate physical links keep latency predictable:
- **USB (`scrcpy` → `v4l2loopback`)** streams two timestamp-paired `640×480 @ 30 FPS` camera feeds to `/dev/video10` and `/dev/video11`.
- **Wi-Fi AP (`Trashy`, `192.168.4.1:4210`)** carries deadline-aware UDP targets and `50 ms` odometry telemetry (`<ODO,x,y,vx,vy,theta>`).

---

## Repository Structure

| Path | Role |
|---|---|
| `main.py` | End-to-end orchestrator (`--live`, `--sim`, `--sim-vision`, `--replay`), UDP keepalives, preview overlay, and throw logger/recorder |
| `start_cameras.sh`, `stop_cameras.sh` | Launches/stops both Android `scrcpy` camera feeds into `v4l2loopback` (`/dev/video10`, `/dev/video11`) |
| `config/robot.json`, `rig.json` | Active camera sources, frame timing offset (`16.1 ms`), end-to-end latency (`0.12 s`), robot home (`home_y = 0.60 m`), and camera mount geometry (`cam_height_m = 0.78`, `pitch_deg = 14.0°`) |
| `skid_steer_locomotion/skid_steer_locomotion.ino` | ESP32 Core 1 `200 Hz` PI wheel controller, quadrature encoder odometry, curve-and-drive `<POS,x,y>` intercept, `<HOME>` heading-0 return, UDP server (`4210`), and web control UI (`/` and `/bin`) |
| `esp32_wifi_link.py` | Safe connectivity check (`PING` only by default, `--move-test` for explicit `30 cm` floor test) |
| `vision/` | Capture & clock smoothing (`cameras.py`), person-masked stereo blob tracker (`stereo_tracker.py`), checkerboard calibration (`calibrate_stereo.py`), time-sync (`sync_tool.py`), latency measurement (`latency_test.py`), diagnostics (`phones_check.py`, `list_cameras.py`, `preview.py`) |
| `trajectory/` | Free-flight throw confirmation (`throw_filter.py`), weighted gravity-constrained predictor (`trajectory_predictor.py`), interception state machine (`pipeline.py`), landing correction (`calibration.py`), UDP link (`esp32_wifi_link.py`), shared config (`config.py`, `robot_config.py`) |
| `tests/` | Python vision/trajectory/delivery regressions plus native C++ tests of the shared firmware controller and deadline protocol |

---

## Module Breakdown

### Module 1 — Stereo Vision & Trajectory Prediction (Laptop)
- **Dual-camera capture & sync (`vision/cameras.py`):** Per-camera capture threads with `ClockSmoother` median-slope timestamp denoising, `right_offset_ms` compensation, and sub-frame motion extrapolation (`StereoTracker._align`).
- **Person-masked blob tracking (`vision/stereo_tracker.py`):**
  - Default live detector (`--detector blob`) uses MOG2 background subtraction + guarded 4-frame `absdiff` gating, morphology, and epipolar stereo matching at `30 FPS`.
  - Asynchronous `AsyncPersonMasker` (`yolov8n.pt` @ ~7 Hz on CPU) suppresses the thrower's body and outstretched sleeves (`±22 px` X / `±12 px` Y padding). Cache age includes inference time.
- **Free-flight filtering & prediction (`trajectory/`):**
  - `ThrowFilter` accepts all directions after at least six points / 0.16 s, statistically downward acceleration, fitted vertical excursion and a consistent follow-up observation. Clean 30 FPS tracks can confirm at 0.20 s; noisy tracks need more evidence. Prediction uses the same accepted observation window.
  - `TrajectoryPredictor` solves gravity-constrained least squares with recency weighting and MAD outlier rejection to predict landing `(x, y)` at basket rim height (`target_z = 0.29 m`) and 1-sigma uncertainty (`sigma`).
  - `TrajectoryEngine` produces predictions with `sigma <= 0.28 m`, refines targets mid-flight and retains an absolute interception deadline. `LiveController` rejects expired/clipped/physically impossible moves using fresh robot pose and sends `<CATCH,id,x,y,ms>`. The robot stops pursuit at the deadline, holds, then returns home. A new throw waits for actual home position and heading.

### Module 2 — Skid-Steer Locomotion & Interception (ESP32)
- **Hardware:** 4-wheel skid-steer chassis driven by two `BTS7960` H-bridges (`20 kHz` 10-bit PWM, `MIN_DUTY = 0.26`) and four quadrature encoders (`660` counts/wheel rev).
- **Control & UDP Protocol (`192.168.4.1:4210`):**
  - Commands: `<PING>`, `<ZERO>`, `<CATCH,id,x,y,remainingMs>`, `<POS,x,y>`, `<HOME,id>`, `<STOP,id>`, legacy manual `<HOME>` / `<STOP>`, `<VEL,vx,vy,w>`, and the existing bin commands.
  - Targets curve while driving (`HEAD_DRIVE_RAD = 1.05 rad`, `POS_MAX_V = 1.20 m/s`, `POS_MAX_W = 5.0 rad/s`). CATCH fits the landing within the interior basket region (+/-5 cm sideways, +/-10 cm lengthwise), rotating in place for very close lateral targets. Ordinary POS/HOME retain 2 cm positioning.
  - `<HOME>` returns to `(0, 0)` with tighter lateral tolerance (`0.025 m`) and rotates back to `odoTh = 0` (`+Y` forward) ready for the next throw.
  - Web dashboard at `http://192.168.4.1` (manual drive pad + live wheel telemetry) and `/bin` (tilt/gate servo controls).

### Module 3 — Bin Dumping (Tilt & Gate Servos)
- **Hardware & Firmware:** Bin tilt (`PIN_TILT = 18`) and rear gate (`PIN_GATE_L = 19`, `PIN_GATE_R = 23`) servos (`USE_BIN_SERVOS = 1`) are mounted on the chassis and powered independently via a 5 V buck converter.
- **Control:** Triggered on demand over Wi-Fi via the `/bin` web page or UDP commands (`<DUMP>`, `<TILT,deg>`, `<GATE,0|1>`). Automated fill-sensing via ultrasonic sensors (`USE_BIN_SENSORS = 0`, `AUTO_DUMP_DEFAULT = false`) is omitted on this build.

---

## Coordinate Frame & Physical Setup

- **World / Camera frame:** `+X` right of the camera rig, `+Y` forward toward the throwing zone, `+Z` up from the floor (`m`).
- **Robot frame:** `+x` right, `+y` forward from the `<ZERO>` origin. At live startup, `main.py` sends `<ZERO>` and waits for `<ACK,ZERO>`.
- **Pre-run placement:** Place the robot centered at **`home_x = 0.0 m`, `home_y = 0.60 m`** (centering the middle of the `29 × 18 cm` basket under predicted landings) facing **`+Y`** away from the cameras.

---

## Installation & Flashing

### 1. Python Dependencies
```bash
python3 -m pip install -r requirements.txt
# Optional (required for YOLOv8n person masking in live blob mode):
python3 -m pip install -r requirements-vision.txt
```

### 2. Flash ESP32 Firmware
Using `arduino-cli` (`esp32:esp32` core):
```bash
arduino-cli compile --fqbn esp32:esp32:esp32 skid_steer_locomotion
arduino-cli upload -p /dev/ttyUSB0 --fqbn esp32:esp32:esp32 skid_steer_locomotion
```

Build with core 3.3.13. Use `--legacy-firmware` for the restored original sketch.

---

## Quick Start (Live Operation)

1. **Mount and connect both phones over USB** (ADB debugging enabled, no screen sleep), then start the loopback camera streams:
   ```bash
   ./start_cameras.sh
   ```
   *(To stop the streams later, run `./stop_cameras.sh`.)*
2. **Power on the robot** (at `home_x = 0.0`, `home_y = 0.60 m`, facing `+Y`) and connect the laptop to the **`Trashy`** Wi-Fi AP (default `192.168.4.1`).
3. **Verify robot communication (safe ping only):**
   ```bash
   python3 esp32_wifi_link.py
   ```
   *(Add `--move-test` only with clear floor space to run a `30 cm` forward-and-return odometry test.)*
4. **Run live autonomous catching:**
   ```bash
   python3 main.py --live --legacy-firmware --log-throws --show
   ```
   Keep the throwing zone empty during background warmup and wait for `ready`.
   Use compact paper balls and nearby throws with enough flight time for the needed
   turning/travel. Optional `--record` now writes video in a background worker.

---

## Calibration & Bring-Up Utilities

If you reposition or rebuild the camera rig:

1. **Check camera streams & timing sync:**
   ```bash
   python3 -m vision.list_cameras --max-index 12
   python3 -m vision.phones_check --left /dev/video10 --right /dev/video11 --no-window
   python3 -m vision.sync_tool --left /dev/video10 --right /dev/video11 --fps 30 --save
   ```
2. **Capture and solve `9×6` checkerboard stereo calibration:**
   ```bash
   python3 -m vision.calibrate_stereo capture --left /dev/video10 --right /dev/video11
   python3 -m vision.calibrate_stereo solve --cols 9 --rows 6 --square 0.018 --out stereo_calib.npz
   ```
3. **Measure and update `rig.json`** (`cam_height_m`, `pitch_deg`) and **`config/robot.json`** (`home_x`, `home_y`, `right_offset_ms`).
4. **Optional empirical landing correction** after logging real `(true_x, true_y)` floor landings in `logs/throws.csv`:
   ```bash
   python3 -m trajectory.calibration fit logs/throws.csv --out calibration.json
   ```

---

## Simulation, Replay & Automated Tests

```bash
# Run the full test suite (use PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 if ROS pytest plugins are installed globally)
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q tests

# Synthetic trajectory simulation (dry-run by default)
python3 main.py --sim

# Full synthetic stereo image -> vision -> engine dry-run
python3 main.py --sim-vision

# Vision-only dry-run on live cameras (prints predicted commands without moving the robot)
python3 main.py --live --dry-run --show

# Offline replay of a recorded throw
python3 main.py --replay logs/throw_0037.json
```

**Safety:** `--sim`, `--sim-vision`, and `--replay` default to dry-run and never transmit motion commands to the robot unless `--realtime` is explicitly passed.

---

## Catching more kinds of throws (Dec 2026)

- **Any direction, not just toward the cameras.** `FilterConfig.require_approach = False` (default) also accepts vertical, sideways and away throws. Throws toward the cameras still confirm on the original fast path; the others need ~0.35 s of track and a clear gravity curve (`free_min_duration_s`, `free_min_gravity_frac`), so walkers and waving hands are still rejected. Set `require_approach = True` for the old behaviour.
- **Light objects (tissue, paper).** While an object is clearly descending, the filter allows it to fall slower than g (`drag_tol`), and the robot holds `0.55 s` after the predicted impact because drag makes it land later.
- **Higher resolution / 60 fps.** `python3 main.py --live --det-width 640 --width 1280 --height 720 --fps 60` runs detection on a 640-wide shrunk copy so every pixel threshold stays valid. Requires a stereo calibration made at the camera's full size. Bring-up: `CAM_SIZE=1280x720 CAM_FPS=60 BITRATE=12M ./start_cameras.sh`.
- **Offline checks:** `python -m tools.eval_throws --n 200 --fps 30 --noise 0.02` (success rate per throw style) and `python -m tools.bench_yolo` (YOLO speed on this laptop, CPU vs OpenVINO).

---

## Project Status

- **Module 1 (Stereo Vision & Trajectory Prediction):** Automated vision, confirmation and prediction tests pass. The December 1 fixes have not been replayed with the physical rig's untracked calibration or validated as a real catch rate.
- **Module 2 (Skid-Steer Locomotion & Interception):** Existing hardware drives successfully according to the operator. New CATCH positioning/deadline code passes native controller tests and a full ESP32 compile; reflash and physical validation remain necessary.
- **Module 3 (Bin Dumping & Sensors):** Basic dumping implemented and verified at a functional level in hardware and code (tilt/gate servos mounted on dedicated 5 V power, `<DUMP>` UDP + `/bin` web UI); ultrasonic fill/rear sensors (`USE_BIN_SENSORS = 0`) omitted in hardware.
