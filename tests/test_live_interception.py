"""Timing and delivery regressions; no sockets or physical robot are used."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

import main
from trajectory.config import Config
from trajectory.calibration import ThrowLogger
from trajectory.esp32_wifi_link import ESP32WifiLink
from trajectory.live_control import LiveController, minimumTravelTime
from trajectory.mock_vision import MockStereoCamera
from trajectory.pipeline import ACTIVE, Command, TrajectoryEngine


def target(deadline=10.5, throwId=1, x=0.0, y=0.12):
	return Command("target", x=x, y=y, ttl=deadline - 10.0, deadline=deadline, throwId=throwId)


def liveLink(now=10.0, x=0.0, y=0.0, theta=0.0):
	link = ESP32WifiLink(dry_run=True, min_interval_s=0)
	link.dry_run = False  # require real telemetry; constructor has created no socket
	link.parseReply(f"<ODO,{x},{y},0,0,{theta}>", now=now)
	return link


def test_retry_preserves_original_deadline_and_stops_after_it():
	link = ESP32WifiLink(dry_run=True, min_interval_s=0)
	control = LiveController(link)
	assert control.accept(target(), now=10.0)
	control.service(10.05)
	lifetimes = [int(packet.rstrip(">").split(",")[-1]) for packet in link.sent]
	assert 475 <= lifetimes[0] <= 480
	assert 425 <= lifetimes[1] <= 430
	control.service(10.51)
	assert link.sent[-2:] == ["<CATCH,1,0.000,0.000,0>", "<STOP,1>"]
	control.service(10.7)
	assert not any(packet.startswith("<CATCH,1,0.000,0.120,") for packet in link.sent[2:])
	assert not control.accept(target(deadline=12.0), now=10.8)


def test_refinement_cannot_extend_deadline():
	control = LiveController(ESP32WifiLink(dry_run=True, min_interval_s=0))
	assert control.accept(target(), 10.0)
	assert control.accept(target(deadline=11.0, y=0.15), 10.1)
	assert control.deadline == 10.5
	assert control.accept(target(deadline=10.4, y=0.13), 10.15)
	assert control.deadline == 10.4


@pytest.mark.parametrize("command", [target(deadline=9.0), replace(target(), clamped=True),
	                                  target(deadline=10.05, x=0.7), target(x=float("nan"))])
def test_expired_clipped_impossible_and_nonfinite_targets_do_not_move(command):
	link = ESP32WifiLink(dry_run=True)
	assert not LiveController(link).accept(command, 10.0)
	assert link.sent == []


def test_reach_check_uses_current_position():
	link = liveLink(x=0.49)
	control = LiveController(link)
	assert control.accept(target(deadline=10.08, x=0.5, y=0.0), 10.0)
	assert link.sent[0].startswith("<CATCH,1,0.500,0.000,")


def test_stale_telemetry_stops_an_active_catch():
	link = liveLink()
	control = LiveController(link)
	assert control.accept(target(deadline=11.0), 10.0)
	control.service(10.3)
	assert link.sent[-1] == "<STOP,1>"
	assert control.cancelledId == 1


def test_return_home_requires_fresh_position_heading_and_rest():
	link = liveLink(x=0.2)
	control = LiveController(link)
	control.accept(Command("home", throwId=4), 10.0)
	assert link.sent[:2] == ["<CATCH,4,0.000,0.000,0>", "<HOME,4>"]
	assert not control.readyForThrow(10.0)
	link.parseReply("<ODO,0,0,0,0,0.5>", 10.2)
	assert not control.readyForThrow(10.2)
	link.parseReply("<ODO,0,0,0.4,0,0>", 10.3)
	assert not control.readyForThrow(10.3)
	link.parseReply("<ODO,0,0,0,0,0>", 10.4)
	assert not control.readyForThrow(10.4)
	link.parseReply("<ODO,0,0,0,0,0>", 10.51)
	assert control.readyForThrow(10.51)
	assert control.pending is None
	sentCount = len(link.sent)
	control.service(10.6)
	assert len(link.sent) == sentCount
	assert not control.readyForThrow(11.0)


def test_rejected_refinement_still_shortens_old_target_lifetime():
	link = ESP32WifiLink(dry_run=True, min_interval_s=0)
	control = LiveController(link)
	assert control.accept(target(), 10.0)
	assert not control.accept(target(deadline=10.1, x=0.7, y=0), 10.01)
	assert control.deadline == 10.1
	control.service(10.12)
	assert link.sent[-1] == "<STOP,1>"


def test_sideways_bound_accounts_for_required_turn_and_reverse():
	straight = minimumTravelTime(0, 0, 0, 0, 0.3)
	sideways = minimumTravelTime(0, 0, 0, 0.3, 0)
	assert sideways > straight
	assert minimumTravelTime(0, 0, 0, 0, -0.3) == pytest.approx(straight)
	assert minimumTravelTime(0, 0, 0, 0.01, 0) == 0


def test_link_parses_capability_heading_and_id_ack():
	link = ESP32WifiLink(dry_run=True)
	link.parseReply("<CAPS,CATCH1><ACK,CATCH,42><ODO,0.1,0.2,0.3,0.4,0.5>", 5.0)
	assert "CATCH1" in link.capabilities
	assert link.catchAck == (42, 5.0)
	assert link.odo == (0.1, 0.2, 0.3, 0.4, 5.0)
	assert link.heading == (0.5, 5.0)
	link.parseReply("<ODO,nan,0,0,0><ACK,CATCH,broken>", 6.0)
	assert link.odo[-1] == 5.0
	assert link.catchAck == (42, 5.0)


def test_engine_subtracts_processing_age_and_does_not_act_on_old_frames():
	config = Config()
	config.engine.home_y = 0.69
	config.engine.latency_s = 0.12
	packets, _ = MockStereoCamera(fps=30, noise_std_meters=0).generate_throw(
		start_pos=(0, 0.8, 1.3), velocity=(0, 0, 2))
	fresh, stale = TrajectoryEngine(config), TrajectoryEngine(config)
	freshTargets, staleTargets = [], []
	for packet in packets:
		first = fresh.update(packet, now=packet["timestamp"])
		second = stale.update(packet, now=packet["timestamp"] + 0.65)
		if first is not None and first.kind == "target":
			freshTargets.append(first)
		if second is not None and second.kind == "target":
			staleTargets.append(second)
	assert freshTargets
	assert not staleTargets


def test_engine_emits_stop_at_intercept_and_home_after_hold():
	config = Config()
	config.engine.home_y = 0.69
	engine = TrajectoryEngine(config)
	packets, _ = MockStereoCamera(fps=30, noise_std_meters=0).generate_throw(
		start_pos=(0, 0.8, 1.3), velocity=(0, 0, 2))
	first = None
	for packet in packets:
		command = engine.update(packet)
		if command is not None and command.kind == "target":
			first = command
			break
	assert first is not None
	assert engine.tick(first.deadline + 0.001).kind == "stop"
	assert engine.state == ACTIVE
	assert engine.tick(first.deadline + 0.05) is None
	home = engine.tick(first.deadline + config.engine.hold_after_impact_s + 0.01)
	assert home.kind == "home" and home.throwId == first.throwId


def test_valid_earlier_impact_refinement_stops_old_pursuit(monkeypatch):
	engine = TrajectoryEngine()
	packets, _ = MockStereoCamera(fps=30, noise_std_meters=0).generate_throw()
	prediction = engine.predictor.predict(packets[:8])
	engine._activate(prediction, prediction.ttl - engine.cfg.engine.latency_s, prediction.t_ref)
	now = prediction.t_ref + 0.01
	earlier = replace(prediction, t_impact=now + engine.cfg.engine.latency_s - 0.05)
	monkeypatch.setattr(engine.predictor, "predict", lambda points: earlier)
	command = engine._refine(packets[:8], now)
	assert command.kind == "stop"
	assert command.throwId == engine.last_command.throwId
	assert engine._t_impact < now


def test_latency_credit_is_bounded_and_does_not_renew_flight():
	engine = TrajectoryEngine()
	engine.cfg.engine.latency_s = 0.12
	packets, _ = MockStereoCamera(fps=30, noise_std_meters=0).generate_throw()
	prediction = engine.predictor.predict(packets[:8])
	stamp = prediction.t_ref
	assert engine._decisionDeadline(prediction, stamp, stamp + 0.02) == pytest.approx(prediction.t_impact - 0.10)
	assert engine._decisionDeadline(prediction, stamp, stamp + 0.20) == pytest.approx(prediction.t_impact - 0.09)
	engine.cfg.engine.latency_s = 0
	assert engine._decisionDeadline(prediction, stamp, stamp + 0.20) == prediction.t_impact


def test_throw_csv_is_written_after_intercept_not_before_first_command(tmp_path):
	logger = ThrowLogger(str(tmp_path / "throws.csv"))
	engine = TrajectoryEngine(logger=logger)
	packets, _ = MockStereoCamera(fps=30, noise_std_meters=0).generate_throw()
	for packet in packets:
		command = engine.update(packet)
		if command is not None and command.kind == "target":
			break
	assert command is not None and command.kind == "target"
	assert logger.count == 0
	engine.tick(command.deadline + engine.cfg.engine.hold_after_impact_s + 0.01)
	assert logger.count == 1


def test_powered_live_rejects_old_firmware_without_sending_target(monkeypatch):
	clock = [10.0]
	monkeypatch.setattr(main.time, "monotonic", lambda: clock[0])
	monkeypatch.setattr(main.time, "sleep", lambda delta: clock.__setitem__(0, clock[0] + delta))
	link = liveLink()
	link.capabilities.clear()
	def ping():
		link.parseReply("<ACK,PING>", clock[0])
		return True
	monkeypatch.setattr(link, "ping", ping)
	with pytest.raises(SystemExit, match="firmware is older"):
		main.verifyLiveLink(link)
	assert link.sent == []


def test_powered_live_requires_zero_ack(monkeypatch):
	clock = [10.0]
	monkeypatch.setattr(main.time, "monotonic", lambda: clock[0])
	monkeypatch.setattr(main.time, "sleep", lambda delta: clock.__setitem__(0, clock[0] + delta))
	link = liveLink()
	def ping():
		link.parseReply("<ACK,PING><CAPS,CATCH1>", clock[0])
		return True
	monkeypatch.setattr(link, "ping", ping)
	with pytest.raises(SystemExit, match="acknowledge ZERO"):
		main.verifyLiveLink(link)
	assert link.sent == ["<ZERO>", "<ZERO>", "<ZERO>"]


def test_live_loop_delivers_deadline_protocol_and_returns_home(monkeypatch, tmp_path):
	clock = [100.0]
	monkeypatch.setattr(main.time, "monotonic", lambda: clock[0])
	packets, _ = MockStereoCamera(fps=30, noise_std_meters=0, t0=100.0).generate_throw(
		start_pos=(0, 1.2, 1.3), velocity=(0, -0.6, 2))
	for index in range(1, 65):
		packets.append({"timestamp": 101.0 + index / 30, "detected": False,
		                "X": 0, "Y": 0, "Z": 0, "blob_area": 0})
	state = {"index": -1, "released": False}
	image = np.zeros((2, 2, 3), dtype=np.uint8)
	class Cameras:
		def __init__(self, *args, **kwargs):
			self.last_times = (100.0, 100.0)
		def read(self, *args, **kwargs):
			state["index"] += 1
			if state["index"] >= len(packets):
				raise KeyboardInterrupt
			t = packets[state["index"]]["timestamp"]
			clock[0] = t
			self.last_times = (t, t)
			return t, image, image, state["index"]
		def release(self):
			state["released"] = True
	class Tracker:
		def __init__(self, *args, **kwargs):
			self.last_debug = {"reason": "ok"}
		def process(self, *args):
			return packets[state["index"]]
		def close(self):
			pass
	calib = tmp_path / "calib.npz"
	calib.touch()
	rig = tmp_path / "rig.json"
	rig.touch()
	monkeypatch.setattr("vision.cameras.StereoCameras", Cameras)
	monkeypatch.setattr("vision.stereo_tracker.StereoTracker", Tracker)
	monkeypatch.setattr("vision.stereo_tracker.StereoCalibration.load", lambda path: SimpleNamespace(image_size=(2, 2)))
	monkeypatch.setattr("vision.stereo_tracker.RigGeometry.load", lambda path: object())
	monkeypatch.setattr("cv2.destroyAllWindows", lambda: None)
	link = ESP32WifiLink(dry_run=True, min_interval_s=0)
	monkeypatch.setattr(main, "make_link", lambda args: link)
	args = SimpleNamespace(left="0", right="1", calib=str(calib), rig=str(rig), fps=30,
		right_offset_ms=0, latency_s=0.12, detector="blob", yolo_model="unused", yolo_confidence=0.18,
		yolo_device="cpu", no_person_mask=False, person_model="unused", det_width=640, record=False,
		swap=False, log_throws=False, throw_log=str(tmp_path / "throws.csv"), correction=None,
		home_x=0.0, home_y=0.69, show=False, verbose=False, dry_run=True)
	main.mode_live(args)
	assert any(packet.startswith("<CATCH,1,") and not packet.endswith(",0>") for packet in link.sent)
	assert "<STOP,1>" in link.sent and "<HOME,1>" in link.sent
	assert not any(packet.startswith("<POS,") for packet in link.sent)
	assert state["released"]
