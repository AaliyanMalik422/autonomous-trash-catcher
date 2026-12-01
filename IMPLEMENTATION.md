# Autonomous Trash-Catching Robot — Living Implementation & Context Doc

> **Maintenance Rule:** Update this file whenever hardware specs, camera bring-up, calibration files, detector/filter/predictor/engine parameters, firmware constants, or verified test status change. Do not omit empirically observed constraints or failure modes.

## December 1, 2026 — Current interception implementation

**Deployment:** pull `main`, flash the updated `skid_steer_locomotion/` sketch
with both included `.hpp` files, and use `python3 main.py --live --log-throws --show`.
The dated bring-up narrative below is retained as
historical evidence; older timing/tolerance claims are superseded by this section.

- Operator reports: nearby paper balls; normal launch is `python3 main.py --live
  --log-throws --show`; manual driving is decent; basket remains 29 x 18 cm at a
  24 cm rim. Most misses stop short; others arrive late and drive over the ball.
- Reviewed `live_stereo.mp4` (2,597 frames, nominal 30 FPS). The clearest early
  throw has a ball candidate by frame 394, first subtle robot movement around
  411–412, and rim-height passage around 414–416. Video nominal time is not a
  measured wall-clock latency. No calibration NPZ/model was present in Git or ZIP.
- Capture now consumes each left/right source sequence once. Guarded motion
  alignment can span 100 ms after a skipped frame, only with <=20 ms skew,
  bounded displacement and recent tracking. Person-mask expiry includes inference
  time. Preview uses the actual rectified detector images and redraws at 15 Hz.
- Frame differences now act only as a motion gate; OR-ing them into foreground
  had recreated previous ball positions and biased centroids. The exact default-seed
  synthetic image scenario improves from 10.7 cm median 3D error to 0.24 cm after
  removing these ghosts. Its old emitted target was 24.1 cm wrong. The synthetic
  image CLI demo uses a fully visible arc rather than a random lob leaving the FOV.
- Throw confirmation uses six points, a >=0.16 s baseline, statistically downward
  acceleration, >=8 cm fitted vertical excursion, curvature/jerk consistency and
  another 0.03 s of consistent evidence. All directions use that evidence gate.
  Prediction receives the accepted recent inlier window. Clean vertical synthetic
  confirmation improves 0.50 -> 0.20 s at 30 FPS; the old three-point approaching
  shortcut was removed because it could trigger without free-flight evidence.
- New live transport: `<CATCH,id,x,y,remainingMs>` (0..4000 ms), scoped
  `<HOME,id>` / `<STOP,id>`, `<CAPS,CATCH1>` on PING, and optional heading appended
  to ODO. IDs close on expiry/cancellation; retries cannot renew the deadline,
  old scoped terminal packets cannot cancel newer catches, and a zero-lifetime
  CATCH closes even an unseen ID. Native manual commands remain available.
- CATCH arrival is inside an interior basket rectangle (+/-5 cm lateral,
  +/-10 cm longitudinal), leaving 4 / 4.5 cm edge margins. For <=10 cm radial
  offsets the controller can rotate under the target. POS/HOME require a true
  2 cm distance; the old 11 cm lateral false-arrival condition is removed.
  Motor limits, pins, wheel geometry and encoder calibration were not raised.
- Live delivery rejects clipped/expired/physically impossible targets using fresh
  position and heading. Reachability is an optimistic lower bound, not a hardware
  ETA guarantee. CATCH retries at 40 ms until acknowledgment, then 100 ms; its
  remaining lifetime decreases. Re-arming requires fresh home pose and rest.
- Decision time includes actual processing age. The legacy camera-to-decision
  `latency_s` includes the helper's default 30 ms processing budget, so only that
  bounded portion is credited once; additional processing still consumes time.
- CSV logging occurs after the interception, video encoding uses a bounded
  latest-pair worker, and `--log-throws` also creates `logs/live_events.jsonl`.
- Full sketch compile passed: Arduino CLI 1.6.0, Espressif core 3.3.13,
  `esp32:esp32:esp32`. Build size 994,402 bytes; global data 48,652 bytes. The only
  warning was the existing disabled-ultrasonic `readCm` function being unused.
  Shared C++ controller/parser/deadline code passes 86 native checks.
- No physical post-update catch test was possible. Fixed-gravity prediction still
  limits floating tissue/irregular drag; synthetic target accuracy is not a catch
  rate. The legacy holonomic `trajectory.sim` is explicitly labelled accordingly.

---

## 1. Project Scope, Workspace & Runtime Environment

- **Goal:** Track thrown trash objects in 3D using two synchronized USB phone cameras and intercept them with a 4-wheel skid-steer ESP32 robot carrying an open-top basket.
- **Module Scope:**
  - **Module 1 (Stereo Vision & Trajectory Prediction — active):** Laptop Python/OpenCV pipeline (`vision/`, `trajectory/`, `main.py`).
  - **Module 2 (Skid-Steer Locomotion & Interception — active, Wi-Fi stability fix pending):** ESP32 firmware (`skid_steer_locomotion/skid_steer_locomotion.ino`) + Wi-Fi UDP client (`trajectory/esp32_wifi_link.py`).
  - **Module 3 (Bin Tilt/Gate Servos & Fill/Rear Ultrasonics — tilt servos mounted, ultrasonics absent):** Servo control (`USE_BIN_SERVOS 1`) compiled in; tilt servos mounted and powered via separate battery + 5V buck converter; **no ultrasonic sensors installed** (`USE_BIN_SENSORS 0`, `AUTO_DUMP_DEFAULT false`).
- **Git Branch:** `main` (consolidated final working code, configs, firmware, scripts, and tests; local `logs/*`, `calib_images*/`, `*.npz`, `*.pt`, `*.ts`, and `*.mp4` excluded via `.gitignore`).
- **Laptop Compute Environment (shifted Nov 28):**
  - Lenovo ThinkBook 14 G8 IAL (Intel Arrow Lake-P integrated graphics, CPU-only), Ubuntu `26.04.1 LTS` (`resolute`), kernel `7.0.0-44-generic` with `v4l2loopback 0.15.3` DKMS module.
  - Active `python3`: `/home/aaliyan-malik/anaconda3/bin/python3` (`Python 3.14.6`), OpenCV `5.1.0`, PyTorch `2.15.0+cpu`, Ultralytics `8.4.220`, `pyserial 3.5`, `numpy 2.4.6`, `matplotlib 3.11.0`, `pytest 9.0.3`.
  - Core deps (`requirements.txt`): `numpy>=1.24`, `opencv-python>=4.8`, `pyserial>=3.5`, `matplotlib>=3.7`, `pytest>=7.0`.
  - Vision extra deps (`requirements-vision.txt`): `ultralytics>=8.4.0,<9.0.0`.
  - **Note on Python & CLI tools:** `clip` (required for text prompts in `YOLOE`) is **not** installed. Working `scrcpy 5.0.1` + `adb 37.0.1` live at `$HOME/opt/scrcpy/scrcpy-linux-x86_64-v5.0.1/` (also added to `~/.bashrc` `PATH`); `git` is installed.
- **Model Assets in Repo Root:**
  - `yolov8n.pt` (`6.3 MB`) — used by `AsyncPersonMasker` for `person` detection in live `--detector blob` mode.
  - `yoloe-26n-seg.pt` (`12 MB`) & `mobileclip2_b.ts` (`243 MB`) — optional open-vocabulary `--detector yoloe` assets.

---

## 2. Camera Hardware, USB Bring-Up & Synchronization

### Physical Camera Rig
- **Left Camera (`/dev/video10`, card `"StereoLeft"`):**
  - Xiaomi Redmi (`24116RACCG`), Android 16, ADB serial `fec6wctc4ta6m7mv`.
  - Mounted physically inverted → `start_cameras.sh` defaults `ROTATE_LEFT=180` (`--capture-orientation=180`).
- **Right Camera (`/dev/video11`, card `"StereoRight"`):**
  - Xiaomi Redmi (`23117RA68G`), Android 16, ADB serial `dqeu89yh7xso8dq4`.
  - Mounted upright → `ROTATE_RIGHT` empty by default.
- **Hardware Stream Limits (`scrcpy 5.0.1` `--list-camera-sizes`):**
  - Both rear cameras (`--camera-id=0`) at `640×480` expose **only `fps={10, 15, 20, 24, 30}`**. **`60 FPS` is not supported at `640×480`** by the phone camera hardware/HAL.
  - Lighting context: outdoor/dim night tests introduce motion blur on fast dark-against-dark or streak throws.
- **Robot Link vs Camera Link:** Strictly separate links — USB cables carry camera video (`scrcpy` → `v4l2loopback`), Wi-Fi AP (`Trashy`) carries UDP commands (`192.168.4.1:4210`).

### Bring-Up & Teardown Scripts (`start_cameras.sh`, `stop_cameras.sh`)
- `start_cameras.sh` ensures `v4l2loopback` nodes `/dev/video10` and `/dev/video11` exist (`devices=2 video_nr=10,11 card_label="StereoLeft","StereoRight" exclusive_caps=1`) and prepends `$HOME/opt/scrcpy/scrcpy-linux-x86_64-v5.0.1` to `PATH` (when present) before running `adb devices -l`.
- Kills stale `scrcpy.*v4l2-sink` processes, launches Left with explicit `--port=27183` and Right with `--port=27184` (avoiding parallel scrcpy ADB tunnel port collision), wraps calls with `stdbuf -oL -eL` for unbuffered stdout flushing.
- Writes logs to `logs/cam_left.log` and `logs/cam_right.log` instead of `/tmp/cam_*.log` (avoiding root-owned `/tmp` permission lockouts).
- Polls up to 12 s until both processes are alive and both logs print `v4l2 sink started`.
- `stop_cameras.sh` runs `pkill -f "scrcpy.*v4l2-sink"`.

### Capture, Clock Smoothing & Sync (`vision/cameras.py`, `vision/sync_tool.py`)
- **`open_capture()` V4L2 Fix:** OpenCV 5.0 fails if `/dev/video10` is opened by string with `CAP_V4L2`; `open_capture()` extracts integer index (`10`, `11`) and calls `cv2.VideoCapture(int(rem), cv2.CAP_V4L2)` (with path/FFmpeg fallbacks), applies `width`, `height`, `fps`, and `CAP_PROP_BUFFERSIZE=1`.
- **`_Source`:** Per-camera capture thread keeping a 12-frame deque (`maxlen=12`), `RECONNECT_AFTER_S=3.0`, and `ClockSmoother(n=40, max_dev_frac=0.4)` (median-slope linear fit over monotonic arrival timestamps to remove USB/decoding jitter).
- **`StereoCameras`:** `max_skew_s = 0.6 / max(fps, 1)` (`20.0 ms` at 30 FPS). Anchors each pair on the older head after applying `right_offset_s`, exposing `last_times = (t_left, t_right + offset)` for motion-compensated triangulation (`StereoTracker._align`).
- **Measured Time Sync (`python -m vision.sync_tool --save`):**
  - Cross-correlation of Gaussian-blurred (`9×9`) frame-diff motion energy on `1 kHz` grid with parabolic refinement gave **`right_offset_ms = +24.4 ms`** (`match score = 0.84`), saved directly into `config/robot.json`.

---

## 3. Coordinate Frames, Calibration Files & Measured Geometry

### Shared Coordinate Convention
- **Camera/World frame (`vision/` + `trajectory/`):**
  - `+X`: right of camera rig (m).
  - `+Y`: forward along optical axis toward throwing zone (m).
  - `+Z`: vertically upward from floor (m).
- **Robot frame (`skid_steer_locomotion.ino` + `TrajectoryEngine._to_robot_frame`):**
  - `rx = sign_x * (cx - home_x)` (`sign_x = 1.0`, `+x` = robot right).
  - `ry = sign_y * (cy - home_y)` (`sign_y = 1.0`, `+y` = robot forward).
  - `odoTh` integrates CCW (`(dR - dL) / (2 * HALF_TRACK)`).
  - **Pre-run physical setup requirement:** Before running `main.py --live` (which sends `<ZERO>` at startup), place the robot at **`home_x=0.0 m, home_y=0.78 m`** facing **`+Y`** away from the cameras.

### Configuration Files (`config/robot.json`, `rig.json`)
- **`config/robot.json`** (all keys loaded & validated by `trajectory/robot_config.py`):
  ```json
  {
    "left": "/dev/video10",
    "right": "/dev/video11",
    "swap": false,
    "fps": 30,
    "width": 640,
    "height": 480,
    "right_offset_ms": 16.6,
    "latency_s": 0.12,
    "wifi_ip": "192.168.4.1",
    "wifi_port": 4210,
    "home_x": 0.0,
    "home_y": 0.78,
    "calib": "stereo_calib.npz",
    "rig": "rig.json",
    "correction": "calibration.json"
  }
  ```
- **`rig.json`**:
  ```json
  {
    "cam_height_m": 0.78,
    "pitch_deg": 14.0,
    "cam_x_m": 0.0,
    "cam_y_m": 0.0
  }
  ```
  - Transform (`RigGeometry.cam_to_world`): `X = xc + cam_x_m`, `Y = -yc*sin(pitch) + zc*cos(pitch) + cam_y_m`, `Z = cam_height_m - yc*cos(pitch) - zc*sin(pitch)`.

### Stereo Calibration (`stereo_calib.npz`, `vision/calibrate_stereo.py`)
- `calibrate_stereo.py` capture defaults to `--rotate-180` = `False` (matching `main.py`, with runtime `r` toggle) and supports `solve --prune N --target-rms` (greedy leave-one-out outlier dropping) followed by joint `cv2.CALIB_USE_INTRINSIC_GUESS` refinement and `cv2.stereoRectify(..., alpha=0)`.
- **Current `stereo_calib.npz` metrics:**
  - Solved from `15` pruned pairs out of `25` usable pairs (`26` captured in `calib_images_new/`, `9×6` inner corners, `square = 0.018 m`) using principal-point-constrained intrinsics (`CALIB_FIX_PRINCIPAL_POINT | CALIB_FIX_ASPECT_RATIO | CALIB_ZERO_TANGENT_DIST | CALIB_FIX_K3`), `--alpha 0.65`, and `--yaw-px 22.0`.
  - Image size: `(640, 480)`
  - Rectified focal length: **`493 px`** | Baseline: **`7.3 cm`** | Stereo RMS: **`1.172 px`**
  - Verified on `logs/live_stereo.mp4` (`14:02`): restores real room depth (`~2.1–2.4 m` thrower on rug, `~3.8–4.4 m` back wall/sofa) instead of the unconstrained `+41 px` infinity bias.

### Empirical Landing Correction (`trajectory/calibration.py`)
- `calibration.json` does **not** exist yet (`LandingCorrection` defaults to identity `A=I, b=0`).
- Workflow: run `main.py --live --log-throws` (writes `logs/throws.csv` with `CSV_FIELDS`: `throw_id, pred_x, pred_y, ttl_at_first_send, sigma, n_points, vx, vy, vz, x0, y0, z0, true_x, true_y`), measure actual floor landing `(true_x, true_y)` with tape measure, then run `python3 -m trajectory.calibration fit logs/throws.csv --out calibration.json` (ridge-regularized `ridge=3.0` toward identity).

---

## 4. Vision Pipeline (`vision/stereo_tracker.py` & Auxiliary Modules)

### A. Motion Detector (`DetectorConfig` & `BlobDetector`)
Current active defaults in `vision/stereo_tracker.py`:

| Parameter | Value | Purpose |
|---|---:|---|
| `history` | `300` | MOG2 background history length |
| `var_threshold` | `24.0` | MOG2 Mahalanobis squared threshold (balances streak retention vs night sensor noise) |
| `learning_rate` | `0.015` | Post-warmup adaptation rate (clears lighting shifts faster without erasing thrown balls) |
| `min_area` | `65.0` px | Rejects 45–65 px sensor/lighting flicker specks |
| `max_area` | `20000.0` px | Aligned with `FilterConfig.max_area`; retains fast close motion-blurred ball streaks |
| `max_row_diff_px` | `40.0` px | Epipolar row tolerance (covers 30 Hz sub-frame motion blur) |
| `max_prealign_row_diff_px` | `65.0` px | Pre-alignment row tolerance when async camera timestamps differ |
| `min_disparity_px` | `2.0` px | Minimum `ul - ur` |
| `max_depth_m` | `8.0` m | Maximum valid triangulated `zc` |
| `max_area_ratio` | `5.0` | Max L/R blob area ratio for stereo pairing |
| `open_kernel` | `3` px | Morphological opening ellipse (drops isolated specks) |
| `close_kernel` | `5` px | Morphological closing applied *before* opening (bridges motion-blurred streaks) |
| `dilate_iter` | `2` | Post-open dilation iterations |
| `warmup_frames` | `15` | Initial frames (`lr=-1`) where detections are suppressed |
| `person_exclusion_px` | `20` px | Exclusion halo around contours `> max_area` (`80 px` continuity bypass) |
| `use_frame_diff` | `True` | ORs guarded frame-diff with MOG2 and gates contours on 4-frame `absdiff` motion (blocks static auto-exposure wall locks) |
| `frame_diff_thresh` | `28` | `absdiff` threshold (suppresses faint floor shadows); diff/gate ignored if `>= 15%` of frame triggers |
| `max_candidates` | `8` | Top-N L/R candidates passed to joint stereo matcher |

- **Processing per image (`detect_candidates`):** `(3, 3)` Gaussian blur → MOG2 (`var_threshold = 32.0`) → guarded `absdiff` → `MORPH_CLOSE (5×5)` → `MORPH_OPEN (3×3)` → `dilate (2)` → contour filtering & scoring:
  - If `ignore_boxes` (`AsyncPersonMasker`) contains `(cx, cy)` with `±22 px` horizontal / `±12 px` vertical padding: suppressed (`fast_ball` disabled by `person_fast_bypass_px = 999.0`, no `tracked_near` latching inside the padded person box, `max_area = 20000.0`).
  - If morphological `person_zone` contains `(cx, cy)`: suppressed unless `last_xy` exists within **`80.0 px`**.
  - Score: `1.5 * (1 / (1 + dist/60)) + 0.25 * circ` when tracking `last_xy`; otherwise `0.25 * circ + 0.35 * min(area/2500, 1.0)` (favors real foreground balls over faint floor shadows/noise specks).

### B. Asynchronous Public-Space Person Rejection (`AsyncPersonMasker`)
- Runs pretrained `yolov8n.pt` (`classes=[0]` person, `conf=0.25`, `imgsz=256`, `device="cpu"`, `torch.set_num_threads` capped at `2`) in a daemon worker thread so main 30 FPS vision stays non-blocking.
- Rate-limited at `min_interval_s = 0.14` (`~7 Hz`), with bounding-box cache expiry **`ttl_s = 0.4` s** (tightened from `0.8` s so stale boxes do not persist after a person moves).
- Enabled by default in `main.py --live` when `yolov8n.pt` exists; disable with `--no-person-mask` or override weights via `--person-model`.
- Rendered on `--show` preview as blue `PERSON (ignored)` rectangles.

### C. Joint Stereo Matching & Asynchronous Alignment (`StereoTracker`)
- **`_select_blob_pair`:** Evaluates up to `8 × 8` L/R candidate combinations requiring: `|vl - vr| <= 40.0 px` (`65.0 px` pre-align when async skew `|t_L - t_R| > 1e-4`), `ul - ur >= 2.0 px`, area ratio `<= 5.0`, and `0.2 < zc < 8.0 m`.
  - Cost: `row_err/row_limit + 0.20 * |log(area_ratio)| - 0.15 * (score_l + score_r) - 0.25 * min((al+ar)/5000, 1.0) + (1.5 if world_z < 0.22) + 0.35 * dist(L, _last_l)/80 + 0.35 * dist(R, _last_r)/80`.
- **Sub-frame async compensation (`_align`):** Linearly extrapolates L (`t_left`) and R (`t_right`) detections to common reference timestamp `t` (up to `max_dt = 0.05 s`) using each camera's prior frame, eliminating fast lateral motion stereo depth bias.
- **Continuity across drops:** `_last_l` / `_last_r` are retained across up to `2` missed frames (`_miss_count <= 2`).
- **Diagnostics (`StereoTracker.last_debug`):** Records `reason` (`init`, `warmup`, `no_motion`, `no_left`, `no_right`, `no_stereo_match`, `triangulate_fail`, `ok`), `n_l`, `n_r`, `(ul, vl, ur, vr)`, and `persons_l` / `persons_r`.

### D. Empirical Vision Limitations & Behavioral Tradeoffs
1. **Why YOLOv8 / YOLOE were rejected as the primary ball detector:**
   - Pretrained `yolov8n.pt` (COCO) empirically detected only `1/8` stationary crumpled paper ball close-ups (`sports ball` at `0.19`, `2` misclassified as `donut`, `5` missed) and **`0`** in-flight ball detections across `logs/live_stereo.mp4` frames `1716–1734` (while detecting `person` at `0.86–0.93` in every frame).
   - `yoloe-26n-seg.pt` (`YOLOETrashDetector`, `DEFAULT_TRASH_CLASSES`, `object_family()`) cannot load text classes in system Python without `clip` and is too slow on CPU for dual `640×480` 30 FPS streams.
2. **Why stationary balls are not detected:**
   - `BlobDetector` intentionally learns static objects into the MOG2 background to reject floor clutter, furniture, and parked items. Furthermore, a held/stationary ball has `v = 0` and cannot yield a parabolic landing target until released into free flight.
3. **Why in-hand launches trigger slightly after release (~0.10–0.20 s delay after wrist snap):**
   - While inside `AsyncPersonMasker`'s axis-aligned `person` box (`±22 px` X, `±12 px` Y), motion blobs (hand + ball + sleeves) are suppressed until the ball physically exits the thrower's silhouette; then `ThrowFilter` collects `3` frames (`~0.07 s` at 30 FPS) to confirm free-flight motion.
   - **Operational mitigation:** Throw higher **underhand lobs (`~1.0–1.5 s` airtime)** from `2.5–3.0 m` away, and hold/release slightly clear of the torso silhouette so the rising arc exits the `person` box immediately near the start of flight.

### E. Auxiliary Vision Tools
- `vision/phones_check.py`: measures stream FPS, jitter (`> 8 ms` warn), max stall (`> 150 ms` warn), and frame size mismatch.
- `vision/list_cameras.py`: probes USB indices `0..N-1`.
- `vision/latency_test.py`: fullscreen black/white flash test measuring glass-to-Python latency (`med + processing_s`).
- `vision/preview.py`: single-camera 2D blob preview (`--max-area 15000.0`, `--record-raw`, `r` resets background, stale track cleared on `>0.25 s` gap or `>140 px` jump), saves `logs/real_throws/throw_*.json` for projective holdout testing via `vision/check_throw_prediction.py`.
- `vision/landing_preview.py`, `vision/trash_detection.py`: standalone 2D preview/demo scripts.

---

## 5. Trajectory Filtering, Prediction & Interception Engine (`trajectory/`)

### Complete Configuration (`trajectory/config.py` & `ThrowFilter` / `TrajectoryPredictor` / `TrajectoryEngine`)

| Group | Field | Value | Notes |
|---|---|---:|---|
| **`ZoneConfig`** | `x_min`, `x_max` | `-2.0`, `2.0` m | Trackable camera-frame X |
| | `y_min`, `y_max` | `0.3`, `5.0` m | Trackable camera-frame Y |
| | `reach_x`, `reach_y` | `0.8`, `0.8` m | Robot clamp box around `home` |
| **`FilterConfig`** | `min_area`, `max_area` | `65.0`, `20000.0` px | Aligned with `DetectorConfig` |
| | `min_height_z` | `0.25` m | Must be airborne |
| | `max_gap_s`, `max_jump_m` | `0.25` s, `0.85` m | Gap resets track; outlier guard `max_jump_m + max_speed * dt` |
| | `min_points`, `min_duration_s` | `3`, `0.06` s | Minimum baseline (`3` frames @ 30 FPS) |
| | `min_speed`, `max_speed` | `1.0`, `18.0` m/s | 3D velocity bounds |
| | `approach_sign`, `min_approach_speed` | `-1`, `0.4` m/s | Must approach toward robot (`-vy >= 0.4 m/s`) |
| | `max_xy_rms`, `max_z_rms` | `0.16`, `0.12` m | Straight XY & gravity-adjusted Z RMS limits |
| | `curvature_min_duration_s` | `0.08` s | Unconstrained `Z(t)` quadratic curvature check active once `>= 0.08 s` baseline exists |
| | `reconsider_min_duration_s` | `0.25` s | Longer-baseline curvature check (ignored once `ACTIVE` to avoid mid-flight aborts) |
| | `curvature_tol` | `6.0` m/s² | `|2*polyfit(t,z,2)[0] + g| <= 6.0` (rejects `acc ≈ 0` wall/arm flutter) |
| **`PredictorConfig`** | `g`, `target_z` | `9.81` m/s², `0.24` m | Descending crossing of measured `24 cm` basket rim height |
| | `min_points`, `outlier_sigma`, `use_weights` | `3`, `3.0`, `True` | Predict on `>= 3` points, recency weights `1.0..1.5`, MAD rejection, `NOISE_FLOOR_M = 0.012` |
| **`EngineConfig`** | `send_sigma_m`, `max_wait_s`, `max_sigma_m` | `0.28` m, `0.20` s, `0.28` m | Fire `<POS>` immediately once confirmed with `sigma <= 0.28` |
| | `min_ttl_s`, `latency_s` | `0.01` s, `0.08` s | `latency_s` overridden by `config/robot.json` (`0.12 s`) |
| | `min_update_delta_m` | `0.02` m | Suppress redundant target updates `< 2 cm` |
| | `hold_after_impact_s`, `cooldown_s` | `0.40` s, `0.60` s | Hold under catch, then `<HOME>` + cooldown |
| | `return_home`, `home_x`, `home_y` | `True`, `0.0`, `1.3` m | `home_y` overridden by `config/robot.json` (`0.69 m`) |
| | `sign_x`, `sign_y` | `1.0`, `1.0` | Axis signs (camera → robot frame) |
| | `max_accel`, `max_speed` | `20.0` m/s², `1.20` m/s | Skid-steer reachability (`0.80 * MAX_LIN_DECEL`, `POS_MAX_V`) |

- **Additional `ThrowFilter` checks:**
  - Rejects `detection_confidence < 0.18`, non-monotonic timestamps, unconfirmed sliding window pruned to `max(min_duration_s + 0.08, 0.25) s` (at least `max(min_points, 10)` frames; confirmed tracks up to `80` points) so pre-throw holding frames never poison the parabolic fit at 30 or 60 FPS.
  - Iteratively drops up to `20%` worst points (`max_drop = max(1, n//5)`) when fitting RMS exceeds threshold.
  - Enforces minimum 3D net displacement: `net_disp >= max(0.14, 0.5 * min_speed * dt_span)` (`"stationary jitter"` rejection).
- **State Machine (`TrajectoryEngine`):** `IDLE → TRACKING → ACTIVE → COOLDOWN → IDLE`. Once `ACTIVE`, invalid/post-impact frames are ignored rather than aborting mid-flight with `<HOME>`; `tick()` holds position until `_t_impact + hold_after_impact_s` before sending `<HOME>`.
- **Keepalive in `main.py --live`:** Re-sends active `<POS>` every `1.0 s` (up to `5.0 s`) and `<HOME>` every `0.5 s` (up to `6.0 s`) so `POS_TIMEOUT_MS = 4000` completes catch interception, home return, and heading reset reliably even across dropped UDP packets.
- **Recorded Throws (`Recorder` in `main.py`):** Uses a `12`-packet preroll ring buffer and saves `logs/throw_XXXX.json` whenever an `ACTIVE` episode completes (`> 15` packets). `--record` also writes `logs/live_stereo.mp4` (`1280×480` L|R @ 30 FPS) and prints `[diag] stereo summary`.

---

## 6. ESP32 Firmware & Wi-Fi UDP Protocol (`skid_steer_locomotion.ino`, `trajectory/esp32_wifi_link.py`)

### Hardware Pinout & Calibrated Constants
- **Motor Drivers (`2× BTS7960`, `20 kHz` 10-bit LEDC, `MIN_DUTY=0.26`, `MAX_DUTY=1.0`, `EN` → 3.3V):**
  - `LEFT` (`FL + RL`): `RPWM=32`, `LPWM=33` (ch `2, 3`), `MOTOR_INVERT=false`, `SIDE_TRIM=1.00`.
  - `RIGHT` (`FR + RR`): `RPWM=25`, `LPWM=26` (ch `0, 1`), `MOTOR_INVERT=true`, `SIDE_TRIM=0.98`.
- **Quadrature Encoders (`ENC_COUNTS_PER_WHEEL_REV = 660.0`, 30:1 gearbox, 11 PPR × 2 edges):**
  - `FL`: `(34, 35)` `invert=false` | `FR`: `(36, 39)` `invert=true` | `RL`: `(16, 17)` `invert=false` | `RR`: `(14, 5)` `invert=true` (`34–39` input-only `INPUT`; others `INPUT_PULLUP`).
- **Kinematics & Speed/Position Control (`controlTask` pinned to Core 1 @ `200 Hz`, `CONTROL_PERIOD_US=5000`):**
  - `WHEEL_RADIUS_M = 0.0425`, `HALF_TRACK = 0.23` (calibrated for skid-steer scrub vs geometric `0.127`).
  - Limits: `MAX_WHEEL_MPS = 1.2`, `MAX_LIN_ACCEL = 25.0`, `MAX_LIN_DECEL = 25.0`, `MAX_ANG_ACCEL = 80.0`, `CMD_TIMEOUT_MS = 250`.
  - Side PI: `KP = 0.6`, `KI = 4.0`, `I_LIMIT = 0.5`, `VEL_FILTER_ALPHA = 0.4`.
  - Position mode: `POS_TOL_M = 0.02`, `LAT_TOL_M = 0.11`, `POS_MAX_V = 1.20 m/s`, `POS_MAX_W = 5.0 rad/s`, `K_HEAD = 6.0`, `HEAD_DRIVE_RAD = 1.05`, `POS_TIMEOUT_MS = 4000`; `<HOME>` sets `posAlignHome=true` (`latTol=0.025`, `closeR=0.05`) and rotates back to `odoTh = 0` (`|thErr| > 0.08`) once arrived at `(0, 0)`.
  - **Skid-steer physical constraint:** Cannot strafe sideways; turning 90° and driving `0.5 m` takes `~1.3–1.5 s`, so catchable throws need `~1.0–1.5 s` airtime (high lobs) or trajectories near the robot's driving axis.
- **Basket & Bin Subsystem (Module 3):**
  - **Physical basket opening:** **`29 cm` length × `18 cm` width**, **measured rim height `24 cm` (`PredictorConfig.target_z = 0.24 m`)**. Note `±9 cm` lateral tolerance makes `target_z` and `rig.json` accuracy critical.
  - **Trash target:** Small lightweight objects (e.g., crumpled paper balls).
  - `USE_BIN_SERVOS = 1`, `SERVOS_LIVE_AT_BOOT = false` (limp until first bin command, staggered 400 ms wake), `USE_BIN_SENSORS = 0`, `AUTO_DUMP_DEFAULT = false`.
  - Tilt servos are physically mounted and powered separately by battery via a 5 V buck converter; **no ultrasonic sensors are fitted** (`USE_BIN_SENSORS = 0` remains off).
  - Servos (`50 Hz` 16-bit LEDC, clamped `[15°, 165°]`): `PIN_TILT=18` (ch 4, level `20°`, dump `75°`, `120°/s`), `PIN_GATE_L=19` (ch 5, closed `20°`, open `100°`, `250°/s`), `PIN_GATE_R=23` (ch 6, closed `160°`, open `80°`, `250°/s`), `GATE_SETTLE_MS=300`, `DUMP_HOLD_MS=1500`.

### Wi-Fi, Concurrency, Protocol & Active Disconnect Blocker
- **AP:** SSID `Trashy`, password `12345678`, channel `1`, max `3` clients, `IP 192.168.4.1`, UDP `4210`, HTTP `80`, `WiFi.setSleep(false)`, `WiFi.setTxPower(WIFI_POWER_17dBm)` (prevents peak `19.5 dBm` brownouts).
- **Concurrency:** `portMUX_TYPE stateMux` spinlocks around shared `mode`, `odoX/Y/Th`, `posTx/Ty`, `lastPosMs`, `tgtY/W`, `lastCmdMs` across `Core 0` (`pollUdp` / `httpd`) and `Core 1` (`controlTask`).
- **UDP Commands (`ESP32WifiLink`):** `<PING>`, `<ZERO>`, `<POS,x,y>`, `<HOME>`, `<STOP>`, `<VEL,vx,vy,w>`, `<DUMP>`, `<FILL>`, `<AUTO,0|1>`, `<TILT,deg>`, `<GATE,0|1>`.
- **UDP Replies:** `<ACK,CMD>`, `<ODO,x,y,vx,vy>` (every 50 ms), `<DUMP,STARTED|BUSY|MOVING|BLOCKED|AUTO|DONE>`, `<FILL,fill_cm,rear_cm>`.
- **HTTP Endpoints (`esp_http_server`, `max_open_sockets=5`, `lru_purge_enable=true`):** `/` (arrow pad + speed slider + live L/R speed + `up <sec>s | boot: <reason>` diagnostics), `/drive`, `/status`, `/bin`, `/servo`, `/dump`, `/dist`, `/auto`.
- **Empirical Failure Mode (Nov 28 hardware check):** Bin servos on their isolated 5 V buck operate cleanly, **but switching to the web driving/motion page causes `Trashy` Wi-Fi to repeatedly disconnect and report `no link`**. Primary suspects: (1) motor inrush voltage sag / brownout resetting or desyncing ESP32 radio (`boot: BROWNOUT` on `#diag`), (2) phone OS dropping no-internet AP / channel 1 congestion, or (3) ESP32 flashed with older `WebServer` sketch instead of current `esp_http_server` build. Must be diagnosed and resolved before live catch tests.

---

## 7. CLI Entrypoints (`main.py`) & Historical Logs

- **Modes:** `--sim`, `--sim-vision`, `--live`, `--replay JSON`. (`--sim` / `--sim-vision` / `--replay` force `dry_run=True` unless `--realtime` is explicitly passed; `--live` defaults to Wi-Fi UDP unless `--dry-run` is set; `--wifi` is kept as a compatibility flag).
- **Key Flags:** `--calib`, `--rig`, `--correction`, `--left`, `--right`, `--right-offset-ms`, `--swap`, `--fps`, `--latency-s`, `--config`, `--home-x`, `--home-y`, `--detector {blob,yoloe}`, `--yolo-model`, `--yolo-confidence`, `--yolo-device`, `--person-model`, `--no-person-mask`, `--show`, `--record`, `--log-throws`, `--throw-log`, `--verbose`, `--n`, `--noise`, `--seed`, `--realtime`.
- **Recorded Diagnostic Session (`logs/live_stereo.mp4`, `2569` frames @ `30.0 FPS`, `1280×480`):**
  - Contains early baseline captures (`logs/throw_0001..0006.json`, 36–594 packets) recorded *before* `AsyncPersonMasker` was added and while testing earlier calibration/filter thresholds (`sigma=4.4–182 cm`, late `ttl=0.05–0.28 s` caused by bystander/arm noise and old `0.18 m` calibration).
  - Offline replay after adding `AsyncPersonMasker` (`min_interval_s=0.14`, `ttl_s=0.8` before latest `0.4` tweak) and tightening `curvature_tol=8.5`: median `25.7 ms`/pair (`p95 = 54.1 ms`), **`0` false bystander triggers**.
  - Older monocular `preview.py` captures reside in `logs/real_throws/throw_0001..0004.json`.

---

## 8. Verification Status & Open Action Checklist

### Verified Passing
- **New laptop environment & Pytest (`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q tests`):** **`46 passed in 26.35s`** (Nov 29 on ThinkBook 14 G8 IAL after curvature/uncertainty filter + stereo tracker `max_area=20000` / `max_row_diff_px=40.0` / shadow suppression / airborne scoring / no pre-active cooldown fixes; `0` failures).
- **Widened `14 cm` camera rig calibration (`stereo_calib.npz`, `calib_images_wide/`):** `focal = 560.05 px`, `cx = 246.51`, `cy = 240.38`, `baseline = 13.04 cm` (`0.46 px` row error on `pair_00`, `1.78 cm` checkerboard square vs `1.80 cm` true), plus `vision.sync_tool --save` (`right_offset_ms = 16.6`, match score `0.87`), `rig.json` (`cam_height_m = 0.78`, `pitch_deg = 14.0`), `config/robot.json` (`home_y = 0.69`).
- **Offline replay on recorded `logs/throw_0001..0009.json`:** `0` false triggers across `0007`–`0009` (`0001`–`0004`, `0006`–`0009` all produce `0` target commands; only `0005` triggers with `sigma = 7.1 cm`).
- **Firmware & Wi-Fi link:** `Trashy` AP compiled/flashed over `/dev/ttyUSB0`, `Reset reason: power on (1)`, `Bin: servos 1, sensors 0, auto-dump 0`; user confirmed car driving works again.

### 2-Day Execution Checklist (Video Due Sun Night Nov 29 · Demo Mon Morning Nov 30)
1. **Fix ESP32 Wi-Fi instability under motor load (BLOCKER #1 — ~45–60 min):**
   - Check `#diag` (`up <sec>s | boot: <reason>`) on `http://192.168.4.1` and USB serial `115200` while commanding motion.
   - Verify ESP32 is running latest `skid_steer_locomotion.ino` (`esp_http_server`), isolate ESP32 5V/VIN from motor sag (dedicated buck/power bank or `470–1000 µF` + `100 nF` decoupling, fresh/charged battery), lower `MAX_DUTY` (e.g. `0.75`) / `MAX_LIN_ACCEL` if battery sags, and try `AP_CHANNEL = 6` or `11` if channel 1 is congested.
   - Confirm stability with `nmcli connection up Trashy` + `python3 trajectory/esp32_wifi_link.py` (or `esp32_wifi_link.py`) driving `30 cm` and turning cleanly with `0` drops.
2. **Indoor rig + dry-run vision verification (~45 min):**
   - Measure indoor camera rig height/pitch (`rig.json`) (`target_z` updated to `0.24 m` for the `24 cm` basket rim); verify phones have not shifted in rig.
   - Run `./start_cameras.sh` → `python3 -m vision.phones_check` → `python3 main.py --live --dry-run --show --record`.
   - Throw high underhand paper-ball lobs (`~1.0–1.5 s` airtime) from `2.5–3.0 m`; verify `ttl >= 0.4 s`, `sigma < 0.22 m` (ideally `<= 0.12 m` for the `29 × 18 cm` basket), and `0` bystander triggers.
3. **End-to-end live catching & optional calibration (~90–120 min):**
   - Place robot at `(home_x=0.0, home_y=0.8)` pointing `+Y`, connect `Trashy` Wi-Fi, run `python3 main.py --live --wifi --show --log-throws`.
   - Record tape-measured `(true_x, true_y)` if landings show a systematic bias, then fit `python3 -m trajectory.calibration fit logs/throws.csv --out calibration.json`.
   - Optional (only if catching is already repeatable): trigger `<DUMP>` / `/bin` manually on camera to showcase Module 3 tilt servos.
4. **Video capture & Monday demo readiness (~60 min Sun):**
   - Capture 3–5 clean catches indoors + brief `--sim`/`--show` overlay + system walkthrough for Sunday night video submission; keep `robot.json` / `rig.json` checklist ready for Monday classroom lighting & floor check.


---

## Dec 2026 — Throw-coverage and latency changes (simulation-validated, NOT yet hardware-validated)

| Change | Where | Why |
|---|---|---|
| `require_approach=False`; slow path for non-approaching throws | `trajectory/config.py`, `throw_filter.py`, `pipeline.py` | Vertical / sideways / away throws were rejected by the "approaching" rule (`vy` toward cameras >= 0.4 m/s). Sim: 2-13 % -> 90-99 % reaction. |
| Drag slack while descending (`drag_tol=9`), none while ascending (`drag_up_tol=0`) | `throw_filter._accel_bad` | Tissue falls slower than g. Ascending slack was rejected: it let a hand wave through. |
| `min_speed` 1.0 -> 0.5 m/s | `FilterConfig` | Slow tissue / apex of a vertical lob. |
| `hold_after_impact_s` 0.40 -> 0.55 | `EngineConfig` | Sim tissue lands ~0.2 s after the gravity-only prediction. |
| `--det-width` + `StereoCalibration.scaled()` | `vision/stereo_tracker.py`, `main.py` | Lets 720p/1080p, 60 fps streams use the 640x480-tuned detector. Needs recalibration at the new size. |
| `CAM_SIZE/CAM_FPS/BITRATE/SCRCPY_EXTRA`, `max_buffers=2` | `start_cameras.sh` | Try faster modes / lower v4l2loopback buffering. `max_buffers` only applies when the module is reloaded. |
| `tools/eval_throws.py`, `tools/bench_yolo.py`, `tests/test_free_throws.py` | new | Monte-Carlo success rates, YOLO benchmark, 12 new tests (58 total). |

**Known limits.** (1) 60 fps is not offered at 640x480 by these phones (see section 2); a 60 fps mode means a new stereo calibration. (2) Slow-path throws confirm later (~0.35 s), leaving less time for the robot: a throw landing >0.5 m from home may be unreachable. (3) Pretrained YOLO still does not detect crumpled paper / tissue in flight; a custom-trained model would be needed to use YOLO as the primary detector. (4) Sim noise and drag are assumptions; tune on logged real throws.
