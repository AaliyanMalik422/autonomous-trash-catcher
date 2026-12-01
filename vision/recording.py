"""Bounded background video recording; control never waits for MP4 encoding."""
import json
import threading

import cv2
import numpy as np


class LatestVideoRecorder:
	def __init__(self, path, fps, imageSize):
		self.path = path
		self.writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), float(fps), imageSize)
		if not self.writer.isOpened():
			raise OSError(f"Cannot open video recording {path}")
		self.condition = threading.Condition()
		self.pending = None
		self.stopping = False
		self.dropped = 0
		self.error = None
		self.thread = threading.Thread(target=self._run, daemon=True)
		self.thread.start()

	def submit(self, timestamp, left, right):
		with self.condition:
			if self.stopping or self.error:
				return
			if self.pending is not None:
				self.dropped += 1
			self.pending = (timestamp, left, right)
			self.condition.notify()

	def _run(self):
		try:
			with open(self.path + ".timestamps.jsonl", "w") as timing:
				index = 0
				while True:
					with self.condition:
						self.condition.wait_for(lambda: self.pending is not None or self.stopping)
						if self.pending is None and self.stopping:
							break
						stamp, left, right = self.pending
						self.pending = None
					self.writer.write(np.hstack([left, right]))
					timing.write(json.dumps({"frame": index, "timestamp": stamp}) + "\n")
					index += 1
		except Exception as error:
			self.error = str(error)
		finally:
			self.writer.release()

	def close(self):
		with self.condition:
			self.stopping = True
			self.condition.notify()
		self.thread.join(timeout=2.0)
