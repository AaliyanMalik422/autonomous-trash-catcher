"""Motion gates must not turn an old ball position into a current measurement."""
import cv2
import numpy as np

from vision.stereo_tracker import BlobDetector
from vision.stereo_tracker import StereoTracker
from vision.synthetic import SyntheticRig
from trajectory.config import Config
from trajectory.mock_vision import MockStereoCamera
from trajectory.pipeline import TrajectoryEngine


def testMovingBallIsMeasuredAtItsCurrentPosition():
	detector = BlobDetector()
	background = np.full((240, 320, 3), 100, dtype=np.uint8)
	for _ in range(20):
		detector.detect(background)
	previous = None
	for centerX in (70, 120, 170, 220):
		frame = background.copy()
		cv2.circle(frame, (centerX, 100), 10, (240, 240, 240), -1)
		current = detector.detect(frame, last_xy=previous)
		assert current is not None
		assert abs(current[0] - centerX) < 1
		assert abs(current[1] - 100) < 1
		previous = current[:2]


def testDisappearedBallDoesNotLeaveAMovingGhost():
	detector = BlobDetector()
	background = np.full((240, 320, 3), 100, dtype=np.uint8)
	for _ in range(20):
		detector.detect(background)
	frame = background.copy()
	cv2.circle(frame, (100, 100), 10, (240, 240, 240), -1)
	current = detector.detect(frame)
	assert current is not None
	assert detector.detect(background, last_xy=current[:2]) is None


def testDefaultThirtyFpsRenderedThrowHasAccurateCurrentCoordinates():
	rig = SyntheticRig(seed=0)
	tracker = StereoTracker(rig.calib, rig.rig)
	for index in range(40):
		tracker.process(*rig.render(None), t=-1 + index * 0.01)
	config = Config()
	config.engine.home_x, config.engine.home_y = 0.0, 0.69
	engine = TrajectoryEngine(config)
	packets, landing = MockStereoCamera(fps=30, noise_std_meters=0, seed=0).random_throw(home=(0.0, 0.69))
	errors, targets = [], []
	for packet in packets:
		truth = (packet["true_X"], packet["true_Y"], packet["true_Z"])
		observed = tracker.process(*rig.render(truth), t=packet["timestamp"])
		if observed["detected"]:
			errors.append(np.linalg.norm(np.array([observed["X"], observed["Y"], observed["Z"]]) - truth))
		command = engine.update(observed)
		if command is not None and command.kind == "target":
			targets.append(command)
	assert len(errors) >= 10
	assert np.median(errors) < 0.01
	# The ball leaves view after six samples; an absent command is preferable to a ghost target.
	for command in targets:
		assert np.hypot(command.x - landing["X_land"], command.y + 0.69 - landing["Y_land"]) < 0.05
