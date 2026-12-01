# Exhibition deployment — December 1, 2026

This update fixes verified software defects in stereo pairing, throw confirmation,
catch positioning and command timing. It has been checked with automated tests
and an ESP32 build. It has not been flashed to or catch-tested on the physical robot.

## Install the complete update

1. Stop the old live process. In the existing project folder, run:

   ```bash
   git pull --ff-only origin main
   ```

   If Git reports conflicting local edits, preserve those edits; do not use a hard reset.

2. Upload the updated **whole `skid_steer_locomotion` sketch folder** to the ESP32.
   Open its `.ino` in the Arduino IDE with `position_control.hpp` and
   `catch_deadline.hpp` alongside it. The default ESP32 board build was verified
   with Espressif Arduino core **3.3.13**. For an existing Arduino CLI setup:

   ```bash
   arduino-cli compile --fqbn esp32:esp32:esp32 skid_steer_locomotion
   arduino-cli upload -p /dev/ttyUSB0 --fqbn esp32:esp32:esp32 skid_steer_locomotion
   ```

   Use the actual ESP32 port if it differs. Pulling Python alone does not update firmware.

3. Keep the calibrated phones in their existing rig. Place the basket centre at
   the configured home position, facing +Y away from the cameras. Start the phone
   feeds with `./start_cameras.sh`, connect to **Trashy**, and run:

   ```bash
   python3 main.py --live --log-throws --show
   ```

4. Startup must print **`ESP32 CATCH1 verified; home coordinate zeroed`**.
   Allow the background to settle, then wait for **`ready`** in the preview.
   The host requires a fresh home position, heading and stopped wheels before a new throw.

The new program deliberately detects older firmware and gives the upload instruction.
There is no need to replace the existing stereo calibration or retrain a detector for this update.

## What changed

| Problem | Implemented correction |
| --- | --- |
| A new stereo pair could reuse one camera's old frame | Both source sequences must advance; fresh frames are paired within the skew limit. |
| Frame differencing resurrected the ball's previous position | Difference images now gate motion without adding old ball pixels to current foreground. |
| A skipped frame could disable motion alignment and corrupt depth | A 100 ms baseline is allowed only with bounded skew, displacement and track continuity. |
| Vertical/sideways throws needed 350 ms; a returning vertical arc could look stationary | Statistical flight evidence replaces the fixed slow path; fitted vertical excursion counts the rise and fall. |
| Person boxes could be stale immediately after slow inference | Cache age starts when the source frames were submitted. Person masking remains enabled. |
| The car could stop 11 cm sideways from the target | CATCH uses an interior basket region: +/-5 cm sideways and +/-10 cm lengthwise, in its current heading. |
| Close lateral targets caused unnecessary driving to the exact centre | Within 10 cm radius, CATCH can rotate the basket under the point. POS/HOME still require 2 cm positioning. |
| Coordinates were sent without an interception deadline | CATCH includes a throw ID and remaining lifetime; retries cannot extend it. |
| A lost first packet waited up to one second for a repeat | Unacknowledged CATCH commands retry every 40 ms with a decreasing lifetime. |
| Late HOME/STOP packets could cancel a newer throw | Live terminal commands carry the throw ID; older IDs cannot interrupt newer catches. |
| New throws could start while the car was still returning | Rearming waits for fresh odometry showing home position, heading and rest. |
| Logging/recording competed with initial control | CSV logging moves after the interception; MP4 encoding runs in a bounded background worker. |

The usable basket region leaves **4 cm at each side and 4.5 cm at each end** for
object radius, positioning error and mounting offsets. It assumes the basket
centre corresponds to the existing odometry/target centre and its long axis is
forward. These margins are not a measured guarantee for arbitrary object sizes.

## Verification and remaining physical limits

- The supplied stereo video shows very little robot displacement before several
  balls reach basket height. In the clearest event, the ball is a raw motion
  candidate by frame 394; small basket motion starts around 411–412; the ball
  crosses the rim vicinity around 414–416. The MP4 has fixed nominal 30 FPS,
  so these frame orderings do not establish exact real-time latency.
- A complete calibrated 3D replay was unavailable: the uploaded ZIP and repository
  do not contain `stereo_calib.npz` or the person model. No replacement calibration
  or arbitrary forward-distance correction was invented.
- In an ideal 30 FPS vertical-throw test, first confirmation changes from 0.50 s
  to 0.20 s. With 2 cm synthetic noise, median vertical/sideways/away confirmation
  changes from approximately 0.367 s to 0.267 s. These are software timings.
- Removing the old-position ghost reduced median 3D error from 10.7 cm to 0.24 cm
  in the exact default-seed synthetic image scenario. Its old single target was
  24.1 cm wrong. That random arc leaves the image before enough consistent flight
  evidence exists, so the live-image demo now uses a fully visible synthetic arc.
- Approaching throws now also require flight evidence. Their previous three-point
  fast path could trigger on constant-height motion. The new gate can take longer
  for those throws; it is not described as universally faster.
- The predictor still uses fixed gravity. Compact paper balls are the diagnostic
  target; floating tissue, very irregular light objects, calibration error, wheel
  slip and insufficient flight time remain physical/model limits.
- Expiry requests a controlled stop; wheel inertia does not disappear instantly.
  The reach check is an optimistic impossibility bound using current pose and
  mandatory turning. Passing it does not prove the robot can arrive in time.

`tests/test_free_throws.py` and `tools/eval_throws.py` measure target-coordinate
accuracy. `trajectory.sim` is a legacy holonomic illustration. Neither is a
physical catch-rate claim. Native C++ tests exercise the actual shared firmware
controller, deadline and parser code; the Python suite covers frame pairing,
negative motion examples and end-to-end command lifecycle.

## Diagnostics already enabled by the normal command

- Preview: actual processed stereo pairs per second, host frame age, filter reason,
  and control state. Preview redraws at up to 15 Hz without limiting capture to 15 Hz.
- `logs/live_events.jsonl`: targets, rejections, deadlines, pose and return/stop events.
- `logs/throws.csv`: final accepted prediction and initial available time per completed throw.
- Optional `--record`: background MP4 and a `.timestamps.jsonl` sidecar preserving
  actual pair timestamps even when video frames are dropped.

`latency_s` retains its existing camera-to-decision meaning. The 30 ms processing
budget matches the existing latency helper's default and is credited only once;
processing beyond it reduces the remaining interception time. This update does
not claim to have measured a new camera latency remotely.
