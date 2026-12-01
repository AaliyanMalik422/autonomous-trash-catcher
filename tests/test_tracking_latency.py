import os
import sys
import threading
from collections import deque
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vision import stereo_tracker
from vision import cameras


def makeMasker(monkeypatch, inferenceSeconds):
	clock = SimpleNamespace(now=100.0)
	monkeypatch.setattr(stereo_tracker.time, "monotonic", lambda: clock.now)
	masker = stereo_tracker.AsyncPersonMasker.__new__(stereo_tracker.AsyncPersonMasker)
	masker._lock = threading.Lock()
	masker._event = threading.Event()
	masker._pending = None
	masker._boxes = ([], [])
	masker._boxes_t = 0.0
	masker._stop = False
	masker.ttl_s = 0.4
	masker.min_interval_s = 0.14
	masker.imgsz = 256
	masker.conf = 0.25
	masker.device = "cpu"
	box = SimpleNamespace(xyxy=np.array([[10, 20, 80, 120]]))
	result = SimpleNamespace(boxes=[box])

	def predict(frames, **kwargs):
		assert len(frames) == 2
		clock.now += inferenceSeconds
		masker._stop = True
		return [result, result]

	masker.model = SimpleNamespace(predict=predict)
	return masker, clock


def testPersonMaskExpiresFromSubmissionNotInferenceCompletion(monkeypatch):
	masker, clock = makeMasker(monkeypatch, 0.3)
	frame = np.zeros((2, 2, 3), dtype=np.uint8)
	assert masker.update_and_get(frame, frame) == ([], [])
	masker._run()
	expected = ([(10, 20, 80, 120)], [(10, 20, 80, 120)])
	assert masker.update_and_get(frame, frame) == expected
	clock.now = 100.41
	assert masker.update_and_get(frame, frame) == ([], [])
	assert masker._boxes == ([], [])


def testSlowInferenceCannotReviveAnExpiredPersonMask(monkeypatch):
	masker, clock = makeMasker(monkeypatch, 0.6)
	frame = np.zeros((2, 2, 3), dtype=np.uint8)
	masker.update_and_get(frame, frame)
	masker._run()
	assert masker._boxes == ([], [])
	assert masker.update_and_get(frame, frame) == ([], [])


def testPersonMaskWorkerUsesLatestSubmittedFramePair(monkeypatch):
	masker, clock = makeMasker(monkeypatch, 0.05)
	first = np.zeros((2, 2, 3), dtype=np.uint8)
	latest = np.ones((2, 2, 3), dtype=np.uint8)
	masker.update_and_get(first, first)
	clock.now = 100.2
	masker.update_and_get(latest, latest)
	seen = []
	originalPredict = masker.model.predict

	def captureFrames(frames, **kwargs):
		seen.extend(frames)
		return originalPredict(frames, **kwargs)

	masker.model.predict = captureFrames
	masker._run()
	assert seen[0] is latest and seen[1] is latest
	assert masker._boxes_t == 100.2


def makeCameras(monkeypatch):
	clock = SimpleNamespace(now=1.0)
	monkeypatch.setattr(cameras.time, "monotonic", lambda: clock.now)
	monkeypatch.setattr(cameras.time, "sleep", lambda seconds: setattr(clock, "now", clock.now + seconds))
	leftFrames, rightFrames = [], []
	cams = cameras.StereoCameras.__new__(cameras.StereoCameras)
	cams.L = SimpleNamespace(snapshot=lambda: leftFrames)
	cams.R = SimpleNamespace(snapshot=lambda: rightFrames)
	cams.right_offset_s = 0.0
	cams.max_skew_s = 0.6 / 30
	cams.skew_log = deque()
	cams.last_times = (0.0, 0.0)
	cams._lastPairSeqs = (0, 0)
	return cams, leftFrames, rightFrames


def testStereoPairRequiresBothCamerasToAdvance(monkeypatch):
	cams, leftFrames, rightFrames = makeCameras(monkeypatch)
	leftFrames.append((1.0, "left1", 1))
	rightFrames.append((1.018, "right1", 1))
	first = cams.read(timeout=0.003)
	leftFrames.append((1.033, "left2", 2))
	assert cams.read(first[3], timeout=0.003) is None
	rightFrames.append((1.051, "right2", 2))
	second = cams.read(first[3], timeout=0.003)
	assert second[1:3] == ("left2", "right2")


def testStereoPairStalledCameraDoesNotRepeatDetections(monkeypatch):
	cams, leftFrames, rightFrames = makeCameras(monkeypatch)
	leftFrames.append((1.0, "left1", 1))
	rightFrames.append((1.018, "right1", 1))
	first = cams.read(timeout=0.003)
	for frameIndex in range(2, 7):
		leftFrames.append((1.0 + (frameIndex - 1) / 30, "newLeft", frameIndex))
		assert cams.read(first[3], timeout=0.003) is None


def testStereoPairRetainsThirtyUniquePairsWithAsyncArrival(monkeypatch):
	cams, leftFrames, rightFrames = makeCameras(monkeypatch)
	pairs = []
	lastSeq = -1
	for frameIndex in range(1, 31):
		stamp = 1.0 + (frameIndex - 1) / 30
		leftFrames.append((stamp, ("left", frameIndex), frameIndex))
		assert cams.read(lastSeq, timeout=0.003) is None
		rightFrames.append((stamp + 0.018, ("right", frameIndex), frameIndex))
		pair = cams.read(lastSeq, timeout=0.003)
		assert pair is not None
		pairs.append(pair)
		lastSeq = pair[3]
	assert len(pairs) == 30
	assert len({pair[1] for pair in pairs}) == 30
	assert len({pair[2] for pair in pairs}) == 30
	assert max(abs(skew) for skew in cams.skew_log) <= 0.6 / 30


def testPreviewFramesAreTheSameRectifiedImagesUsedForDetection():
	calib = stereo_tracker.StereoCalibration.ideal(width=32, height=24)
	left = np.zeros((24, 32, 3), dtype=np.uint8)
	right = np.zeros_like(left)
	leftRectified = np.full_like(left, 30)
	rightRectified = np.full_like(right, 50)
	calib.rectify = lambda frameLeft, frameRight: (leftRectified, rightRectified)
	tracker = stereo_tracker.StereoTracker(calib)
	tracker.process(left, right, t=0.0)
	assert tracker.preview_frames[0] is leftRectified
	assert tracker.preview_frames[1] is rightRectified


def testStereoMotionAlignmentSurvivesOneSkippedThirtyFpsFrame():
	calib = stereo_tracker.StereoCalibration.ideal(focal_px=600.0, baseline_m=0.12)
	tracker = stereo_tracker.StereoTracker(calib)
	rightTime = 0.12
	previousTime = rightTime - 2 / 30
	referenceTime = rightTime - 0.018
	velocity, depth = 1.5, 3.0

	def projectX(stamp, baseline):
		return 320 + 600 * (velocity * stamp - baseline) / depth

	previousU = projectX(previousTime, 0.12)
	rightU = projectX(rightTime, 0.12)
	leftU = projectX(referenceTime, 0.0)
	tracker._prev["R"] = (previousTime, previousU, 240.0)
	tracker._last_r = (previousU, 240.0)
	uncorrected = tracker.triangulate(leftU, 240.0, rightU, 240.0)
	assert abs(uncorrected[2] - depth) > 0.8
	aligned = tracker._align("R", rightTime, rightU, 240.0, referenceTime)
	corrected = tracker.triangulate(leftU, 240.0, *aligned)
	assert np.linalg.norm(np.array(corrected) - (velocity * referenceTime, 0.0, depth)) < 0.001


def testLongerMotionBaselineDoesNotBridgeALostOrJumpingTrack():
	tracker = stereo_tracker.StereoTracker(stereo_tracker.StereoCalibration.ideal())
	for lastXY, misses, currentU, referenceTime in (
		(None, 0, 320.0, 0.102),
		((300.0, 240.0), 3, 320.0, 0.102),
		((300.0, 240.0), 0, 420.0, 0.102),
		((300.0, 240.0), 0, 320.0, 0.08),
	):
		tracker._prev["R"] = (0.12 - 2 / 30, 300.0, 240.0)
		tracker._last_r = lastXY
		tracker._miss_count = misses
		assert tracker._align("R", 0.12, currentU, 240.0, referenceTime) == (currentU, 240.0)
