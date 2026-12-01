"""First-decision timing and non-flight rejection, independent of robot hardware."""
import numpy as np
import pytest

from trajectory.mock_vision import MockStereoCamera
from trajectory.throw_filter import ThrowFilter
from trajectory.trajectory_predictor import TrajectoryPredictor


def firstConfirmation(packets):
	tracker = ThrowFilter()
	for packet in packets:
		valid, accepted = tracker.process_frame(packet)
		if valid:
			return packet["timestamp"], accepted
	return None, []


@pytest.mark.parametrize("fps", [30, 60])
@pytest.mark.parametrize("velocity", [(0, -1.2, 2), (0.8, 0, 2), (0, 0.8, 2), (0, 0, 2)])
def test_clean_flight_confirms_early_in_every_direction(fps, velocity):
	camera = MockStereoCamera(fps=fps, noise_std_meters=0)
	packets, landing = camera.generate_throw(start_pos=(0.2, 1.1, 1.3), velocity=velocity)
	firstTime, accepted = firstConfirmation(packets)
	assert firstTime is not None
	assert firstTime <= 0.235
	assert landing["t_land"] - firstTime >= 0.45
	prediction = TrajectoryPredictor().predict(accepted)
	assert prediction is not None
	assert abs(prediction.x - landing["X_land"]) < 0.002
	assert abs(prediction.y - landing["Y_land"]) < 0.002


def test_vertical_lob_near_its_apex_is_not_stationary_jitter():
	camera = MockStereoCamera(fps=30, noise_std_meters=0)
	packets, _ = camera.generate_throw(start_pos=(0.2, 1.1, 1.3), velocity=(0, 0, 1.57))
	firstTime, accepted = firstConfirmation(packets)
	assert firstTime is not None and firstTime <= 0.235
	assert abs(accepted[-1]["Z"] - accepted[0]["Z"]) < 0.14
	assert abs(1.57 - 9.81 * firstTime) < 0.5


@pytest.mark.parametrize("fps", [30, 60])
@pytest.mark.parametrize("kind", ["walker", "wave", "approaching_level", "stationary"])
def test_noise_and_non_ballistic_motion_never_confirm(fps, kind):
	for seed in range(50):
		camera = MockStereoCamera(fps=fps, seed=seed, noise_std_meters=0.025)
		if kind == "walker":
			packets = camera.generate_walker()
		elif kind == "wave":
			packets = camera.generate_hand_wave()
		else:
			packets = camera.generate_walker(speed=0, area=400)
			for packet in packets:
				if kind == "approaching_level":
					packet["Y"] -= 3 * packet["timestamp"]
		firstTime, _ = firstConfirmation(packets)
		assert firstTime is None, f"{kind} at {fps}fps, seed {seed}: {firstTime}"


@pytest.mark.parametrize("fps", [30, 60])
def test_noisy_flight_after_mask_release_survives_missing_frames(fps):
	delays = []
	for seed in range(30):
		camera = MockStereoCamera(fps=fps, seed=seed, noise_std_meters=0.015, dropout_prob=0.1)
		packets, landing = camera.generate_throw(start_pos=(0.2, 1.1, 1.3), velocity=(0.4, 0, 2))
		visible = [packet for packet in packets if packet["timestamp"] >= 0.10]
		firstTime, _ = firstConfirmation(visible)
		assert firstTime is not None, f"No decision after release, seed {seed}"
		assert firstTime < landing["t_land"] - 0.12
		delays.append(firstTime - visible[0]["timestamp"])
	assert np.median(delays) <= 0.30 + 1e-6


def test_prediction_receives_only_the_validated_flight_window():
	camera = MockStereoCamera(fps=30, noise_std_meters=0)
	packets, landing = camera.generate_throw(start_pos=(0.2, 1.1, 1.3), velocity=(0.4, 0, 2))
	held = []
	for index in range(15):
		packet = dict(packets[0])
		packet["timestamp"] = (index - 15) / 30
		held.append(packet)
	firstTime, accepted = firstConfirmation(held + packets)
	assert firstTime is not None
	assert accepted[0]["timestamp"] >= 0
	assert firstTime - accepted[0]["timestamp"] <= 0.35 + 1e-6
	prediction = TrajectoryPredictor().predict(accepted)
	assert prediction is not None
	assert abs(prediction.x - landing["X_land"]) < 0.01
	assert abs(prediction.y - landing["Y_land"]) < 0.01


def test_detection_gap_discards_pending_confirmation():
	camera = MockStereoCamera(fps=30, noise_std_meters=0)
	packets, _ = camera.generate_throw(start_pos=(0.2, 1.1, 1.3), velocity=(0.4, 0, 2))
	tracker = ThrowFilter()
	for packet in packets[:6]:
		assert not tracker.process_frame(packet)[0]
	later = dict(packets[6])
	later["timestamp"] += 0.5
	assert not tracker.process_frame(later)[0]
	assert len(tracker.trajectory_buffer) == 1
