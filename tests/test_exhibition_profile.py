import json
from pathlib import Path
from types import SimpleNamespace

from trajectory.live_control import LiveController
from trajectory.pipeline import Command
from trajectory.robot_config import load_settings


def test_exhibition_profile():
    settings = load_settings(str(Path(__file__).resolve().parents[1] / "config/robot.json"))
    assert (settings.width, settings.height, settings.fps) == (640, 480, 30)
    assert (settings.home_x, settings.home_y, settings.target_z) == (0.0, 0.60, 0.29)
    assert settings.correction is None


def test_rejected_target_log_has_both_coordinate_frames(tmp_path):
    path = tmp_path / "events.jsonl"
    control = LiveController(SimpleNamespace(dry_run=True), str(path))
    prediction = SimpleNamespace(x=1.5, y=0.8, z=0.29)
    cmd = Command("target", x=0.8, y=0.2, ttl=0.4, clamped=True,
                  prediction=prediction, throwId=1)
    assert not control.accept(cmd, now=100.0)
    event = json.loads(path.read_text())
    assert event["prediction_world"] == [1.5, 0.8, 0.29]
    assert event["target"] == [0.8, 0.2]
    assert event["clamped"] and event["dry_run"]
    assert event["reason"] == "landing outside configured reach"
    assert event["session"]


def test_legacy_pos_and_host_deadline():
    sent = []
    link = SimpleNamespace(dry_run=False, legacyFirmware=True,
                           odo=(0.0, 0.0, 0.0, 0.0, 100.0), heading=None,
                           ackTimes={}, pos=lambda x, y: sent.append(("POS", x, y)) or True,
                           stop=lambda: sent.append(("STOP",)) or True,
                           home=lambda: sent.append(("HOME",)) or True)
    control = LiveController(link)
    assert control.pose(100.0) == (0.0, 0.0, 0.0, 0.0, None)
    cmd = Command("target", x=0.1, y=0.1, ttl=0.5, deadline=100.5, throwId=1)
    assert control.accept(cmd, now=100.0)
    assert sent == [("POS", 0.1, 0.1)]
    control.service(now=100.49)
    assert sent[-1] == ("STOP",)
