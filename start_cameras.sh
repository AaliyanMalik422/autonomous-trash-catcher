#!/usr/bin/env bash
# Autonomous Trash Catcher - Dual Phone USB Camera Bring-up
set -e

echo "=========================================================="
echo " Starting Dual Phone USB Camera Streams via v4l2loopback  "
echo "=========================================================="

# 1. Ensure loopback nodes exist
if [ ! -e /dev/video10 ] || [ ! -e /dev/video11 ]; then
    echo "[1/3] Loading v4l2loopback kernel module for /dev/video10 and /dev/video11..."
    sudo modprobe -r v4l2loopback 2>/dev/null || true
    sudo modprobe v4l2loopback devices=2 video_nr=10,11 card_label="StereoLeft","StereoRight" exclusive_caps=1,1
else
    echo "[1/3] /dev/video10 and /dev/video11 already exist."
fi

SCR="$HOME/opt/scrcpy/scrcpy-linux-x86_64-v5.0.1/scrcpy"
if [ -f "$SCR" ]; then
    export PATH="$(dirname "$SCR"):$PATH"
else
    SCR="scrcpy"
fi

# 2. Check ADB devices
echo "[2/3] Checking connected ADB phones..."
adb devices -l

# Kill any existing scrcpy v4l2 streams
pkill -f "scrcpy.*v4l2-sink" 2>/dev/null || true
sleep 1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="$SCRIPT_DIR/logs"
mkdir -p "$LOG_DIR"
LOG_L="$LOG_DIR/cam_left.log"
LOG_R="$LOG_DIR/cam_right.log"

# 3. Launch background streams
echo "[3/3] Launching camera feeds (640x480 @ 30 FPS)..."

# Optional per-camera rotation (Left phone fec6wctc4ta6m7mv is mounted inverted -> 180 by default)
ROTATE_LEFT="${ROTATE_LEFT-180}"
ROTATE_RIGHT="${ROTATE_RIGHT-}"
ROT_L_ARG=""
ROT_R_ARG=""
[ -n "$ROTATE_LEFT" ] && ROT_L_ARG="--capture-orientation=$ROTATE_LEFT"
[ -n "$ROTATE_RIGHT" ] && ROT_R_ARG="--capture-orientation=$ROTATE_RIGHT"

STDBUF=""
command -v stdbuf >/dev/null 2>&1 && STDBUF="stdbuf -oL -eL"

# Left Phone (fec6wctc4ta6m7mv) -> /dev/video10 (explicit port 27183 avoids parallel bind race)
$STDBUF "$SCR" -s fec6wctc4ta6m7mv --port=27183 --video-source=camera --camera-id=0 --camera-size=640x480 --camera-fps=30 --video-bit-rate=2M $ROT_L_ARG --v4l2-sink=/dev/video10 --no-window --no-audio >"$LOG_L" 2>&1 &
PID_L=$!

sleep 1

# Right Phone (dqeu89yh7xso8dq4) -> /dev/video11 (explicit port 27184)
$STDBUF "$SCR" -s dqeu89yh7xso8dq4 --port=27184 --video-source=camera --camera-id=0 --camera-size=640x480 --camera-fps=30 --video-bit-rate=2M $ROT_R_ARG --v4l2-sink=/dev/video11 --no-window --no-audio >"$LOG_R" 2>&1 &
PID_R=$!

# Wait until both v4l2 sinks start (up to 12 s) or a process exits early
for _ in $(seq 1 24); do
    if ! ps -p $PID_L > /dev/null || ! ps -p $PID_R > /dev/null; then
        break
    fi
    if grep -q "v4l2 sink started" "$LOG_L" 2>/dev/null && grep -q "v4l2 sink started" "$LOG_R" 2>/dev/null; then
        break
    fi
    sleep 0.5
done

# Check if processes are running and sinks started
if ps -p $PID_L > /dev/null && ps -p $PID_R > /dev/null && \
   grep -q "v4l2 sink started" "$LOG_L" 2>/dev/null && grep -q "v4l2 sink started" "$LOG_R" 2>/dev/null; then
    echo ""
    echo "=========================================================="
    echo " SUCCESS: Dual USB Cameras are ACTIVE!"
    echo "   Left Camera  -> /dev/video10 (PID: $PID_L)"
    echo "   Right Camera -> /dev/video11 (PID: $PID_R)"
    echo "=========================================================="
    echo "To stop cameras later: ./stop_cameras.sh"
else
    echo ""
    echo "WARNING: One or both streams failed to start. Logs:"
    echo "--- Left Log ($LOG_L) ---"
    cat "$LOG_L" 2>/dev/null || true
    echo "--- Right Log ($LOG_R) ---"
    cat "$LOG_R" 2>/dev/null || true
    exit 1
fi
