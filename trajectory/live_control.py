"""Live interception delivery. Camera/prediction time never restarts a catch deadline."""
import json
import math
import os
import time


def minimumTravelTime(x, y, theta, targetX, targetY, maxSpeed=1.2, maxTurn=5.0):
	"""Optimistic physical bound, not a calibrated arrival-time promise.

	Includes the controller's mandatory stationary turn, then distance at full speed.
	Acceleration, tyre scrub and braking can only make an actual interception slower.
	"""
	dx, dy = targetX - x, targetY - y
	distance = math.hypot(dx, dy)
	proj = -dx * math.sin(theta) + dy * math.cos(theta)
	lat = dx * math.cos(theta) + dy * math.sin(theta)
	if abs(lat) <= 0.05 and abs(proj) <= 0.10:
		return 0.0
	error = (math.atan2(-dx, dy) - theta + math.pi) % (2 * math.pi) - math.pi
	error = min(abs(error), math.pi - abs(error))
	if distance <= 0.10:
		return max(0.0, error - math.asin(min(1.0, 0.05 / distance))) / maxTurn
	corridor = min(0.11, max(0.01, 0.20 * abs(proj)))
	turnTime = 0.0
	if abs(lat) > corridor:
		turnTime = max(0.0, error - 1.05) / maxTurn
	return turnTime + max(0.0, distance - math.hypot(0.05, 0.10)) / maxSpeed


class LiveController:
	def __init__(self, link, eventPath=None):
		self.link = link
		self.pending = None
		self.deadline = 0.0
		self.lastSend = -math.inf
		self.changedAt = 0.0
		self.cancelledId = 0
		self.homeSince = None
		self.lastReason = "waiting for robot pose"
		self.eventPath = eventPath
		self.session = str(time.time_ns())
		if eventPath:
			os.makedirs(os.path.dirname(eventPath) or ".", exist_ok=True)

	def _event(self, kind, now, **values):
		if not self.eventPath:
			return
		try:
			with open(self.eventPath, "a") as file:
				file.write(json.dumps({"event": kind, "time": now, "session": self.session,
				                       "dry_run": self.link.dry_run, **values}) + "\n")
		except OSError as error:
			print(f"[warn] event logging disabled: {error}")
			self.eventPath = None

	def _targetDetails(self, command):
		p = command.prediction
		return {"target": [command.x, command.y], "clamped": command.clamped,
		        "ttl": command.ttl, "sigma": command.sigma,
		        "prediction_world": [p.x, p.y, p.z] if p is not None else None}

	def pose(self, now):
		if self.link.dry_run:
			return (0.0, 0.0, 0.0, 0.0, 0.0)
		odo, heading = self.link.odo, self.link.heading
		if odo is None or not 0 <= now - odo[4] <= 0.25:
			return None
		if getattr(self.link, "legacyFirmware", False):
			return (*odo[:4], None)  # original firmware does not transmit heading
		if heading is None or not 0 <= now - heading[1] <= 0.25:
			return None
		return (*odo[:4], heading[0])

	def readyForThrow(self, now):
		if self.pending is not None and self.pending.kind == "target":
			return False
		pose = self.pose(now)
		if pose is None:
			self.homeSince = None
			self.lastReason = "waiting for fresh robot pose"
			return False
		x, y, vx, vy, theta = pose
		legacy = theta is None
		headingReady = legacy or abs((theta + math.pi) % (2 * math.pi) - math.pi) <= 0.08
		atHome = math.hypot(x, y) <= 0.025 and headingReady and math.hypot(vx, vy) <= 0.06
		if not atHome:
			self.homeSince = None
			self.lastReason = "returning home"
			return False
		if self.homeSince is None:
			self.homeSince = now
		# Legacy HOME realigns the chassis internally, but heading cannot be verified.
		ready = self.link.dry_run or now - self.homeSince >= (1.5 if legacy else 0.10)
		if ready:
			self.lastReason = "ready"
			if self.pending is not None and self.pending.kind == "home":
				self.pending = None
		return ready

	def _reject(self, command, reason, now):
		if (self.pending is not None and self.pending.kind == "target"
				and self.pending.throwId == command.throwId
				and command.deadline is not None and math.isfinite(command.deadline)
				and command.deadline < self.deadline):
			# A bad new coordinate must not hide valid evidence of an earlier impact.
			self.deadline = command.deadline
			self.changedAt = now
			self.lastSend = -math.inf
			self.service(now)
		self.lastReason = reason
		self._event("rejected", now, reason=reason, throwId=command.throwId,
		            **self._targetDetails(command))
		return False

	def accept(self, command, now=None):
		if command is None:
			return False
		now = time.monotonic() if now is None else now
		if command.kind == "target":
			if command.throwId <= self.cancelledId:
				return self._reject(command, "throw already ended", now)
			deadline = command.deadline if command.deadline is not None else now + command.ttl
			if self.pending is not None and self.pending.kind == "target" and self.pending.throwId == command.throwId:
				deadline = min(deadline, self.deadline)
			remaining = deadline - now - 0.02  # reserve UDP/control delivery time
			if not all(math.isfinite(v) for v in (command.x, command.y, deadline)) or remaining <= 0:
				return self._reject(command, "past interception deadline", now)
			if command.clamped:
				return self._reject(command, "landing outside configured reach", now)
			pose = self.pose(now)
			if pose is None:
				return self._reject(command, "no fresh robot pose", now)
			x, y, vx, vy, theta = pose
			# Without heading telemetry, use an optimistic distance-only bound.
			minimum = (max(0.0, math.hypot(command.x - x, command.y - y) - 0.02) / 1.2
			           if theta is None else minimumTravelTime(x, y, theta, command.x, command.y))
			command.reachable = remaining >= minimum
			if not command.reachable:
				return self._reject(command, "insufficient flight time", now)
			self.deadline = deadline
			self.homeSince = None
			self.lastReason = "intercepting"
		elif command.kind in ("home", "stop"):
			if self.pending is not None and self.pending.kind == "target":
				self.cancelledId = max(self.cancelledId, self.pending.throwId)
			self.cancelledId = max(self.cancelledId, command.throwId)
			self.deadline = now + (6.0 if command.kind == "home" else 0.5)
			self.lastReason = "returning home" if command.kind == "home" else "holding after impact"
			if command.kind == "home":
				self.homeSince = None
		else:
			return False
		self.pending = command
		self.changedAt = now
		self.lastSend = -math.inf
		self.service(now)
		self._event(command.kind, now, throwId=command.throwId, deadline=self.deadline,
		            pose=self.pose(now), **self._targetDetails(command))
		return True

	def service(self, now=None):
		now = time.monotonic() if now is None else now
		command = self.pending
		if command is None:
			return
		if command.kind == "target":
			if now >= self.deadline - 0.02 or self.pose(now) is None:
				from .pipeline import Command
				self.accept(Command("stop", throwId=command.throwId), now)
				return
			if getattr(self.link, "legacyFirmware", False):
				if now - self.lastSend >= 0.05 and self.link.pos(command.x, command.y):
					self.lastSend = now
				return
			ack = self.link.catchAck
			acknowledged = ack is not None and ack[0] == command.throwId and ack[1] >= self.changedAt
			interval = 0.10 if acknowledged else 0.04
			if now - self.lastSend >= interval:
				if self.link.catch(command.throwId, command.x, command.y, self.deadline - now - 0.02):
					self.lastSend = now
		else:
			if now > self.deadline:
				self.pending = None
				return
			interval = 0.25 if command.kind == "home" else 0.05
			if command.kind == "stop" and self.link.ackTimes.get("STOP", -math.inf) >= self.changedAt:
				return
			if now - self.lastSend >= interval:
				if getattr(self.link, "legacyFirmware", False):
					ok = self.link.home() if command.kind == "home" else self.link.stop()
				else:
					self.link.endCatch(self.cancelledId)
					ok = self.link.home(self.cancelledId) if command.kind == "home" else self.link.stop(self.cancelledId)
				if ok:
					self.lastSend = now
