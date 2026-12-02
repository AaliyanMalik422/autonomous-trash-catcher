from types import SimpleNamespace

from trajectory.live_control import LiveController
from trajectory.pipeline import Command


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
