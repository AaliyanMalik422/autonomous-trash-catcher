"""Slow video I/O must not block the next control decision."""
import json
import threading

import numpy as np

from vision.recording import LatestVideoRecorder


def test_slow_recorder_keeps_only_latest_pending_pair(monkeypatch, tmp_path):
	started, release = threading.Event(), threading.Event()
	frames = []
	class Writer:
		def __init__(self, *args):
			self.closed = False
		def isOpened(self):
			return True
		def write(self, frame):
			started.set()
			assert release.wait(timeout=1)
			frames.append(frame.copy())
		def release(self):
			self.closed = True
	monkeypatch.setattr("vision.recording.cv2.VideoWriter", Writer)
	path = str(tmp_path / "video.mp4")
	recorder = LatestVideoRecorder(path, 30, (4, 2))
	try:
		for value in (1, 2, 3):
			frame = np.full((2, 2, 3), value, dtype=np.uint8)
			recorder.submit(float(value), frame, frame)
			if value == 1:
				assert started.wait(timeout=1)
		assert recorder.dropped == 1
	finally:
		release.set()
		recorder.close()
	assert len(frames) == 2
	assert frames[0][0, 0, 0] == 1 and frames[1][0, 0, 0] == 3
	assert recorder.writer.closed
	rows = [json.loads(line) for line in (tmp_path / "video.mp4.timestamps.jsonl").read_text().splitlines()]
	assert rows == [{"frame": 0, "timestamp": 1.0}, {"frame": 1, "timestamp": 3.0}]
