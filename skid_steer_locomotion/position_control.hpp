#ifndef POSITION_CONTROL_HPP
#define POSITION_CONTROL_HPP

#include <math.h>

struct PositionControlConfig {
	float positionTolerance;
	float approachTolerance;
	float homeApproachTolerance;
	float maxLinearSpeed;
	float maxAngularSpeed;
	float headingGain;
	float driveHeadingLimit;
	float brakingAcceleration;
	float homeHeadingTolerance;
};

struct PositionMotion {
	float forward;
	float turn;
	bool arrived;
};

struct CatchArea {
	float halfWidth;
	float halfLength;
};

static inline float wrapMotionAngle(float angle) {
	const float pi = 3.14159265358979323846f;
	while (angle > pi) angle -= 2.0f * pi;
	while (angle < -pi) angle += 2.0f * pi;
	return angle;
}

static inline float clampMotion(float value, float limit) {
	return fmaxf(-limit, fminf(limit, value));
}

static inline PositionMotion positionMotion(float dx, float dy, float heading,
		bool alignHome, const PositionControlConfig &config, const CatchArea *catchArea = nullptr) {
	PositionMotion motion = {0.0f, 0.0f, false};
	if (!isfinite(dx) || !isfinite(dy) || !isfinite(heading)) return motion;
	const float distance = hypotf(dx, dy);
	if (!isfinite(distance)) return motion;
	const float c = cosf(heading), s = sinf(heading);
	const float projection = -dx * s + dy * c;
	const float lateral = dx * c + dy * s;
	if (catchArea && fabsf(lateral) <= catchArea->halfWidth && fabsf(projection) <= catchArea->halfLength) {
		motion.arrived = true;
		return motion;
	}
	if (!catchArea && distance <= config.positionTolerance) {
		const float headingError = wrapMotionAngle(-heading);
		if (alignHome && fabsf(headingError) > config.homeHeadingTolerance) {
			motion.turn = clampMotion(config.headingGain * headingError, config.maxAngularSpeed);
		} else {
			motion.arrived = true;
		}
		return motion;
	}

	const float pi = 3.14159265358979323846f;
	float error = wrapMotionAngle(atan2f(-dx, dy) - heading);
	float direction = 1.0f;
	if (fabsf(error) > pi / 2.0f) {
		error = wrapMotionAngle(error + pi);
		direction = -1.0f;
	}
	// Nearby catches can fit the long opening by rotating, without first driving to its center.
	if (catchArea && distance <= catchArea->halfLength) {
		motion.turn = clampMotion(config.headingGain * error, config.maxAngularSpeed);
		return motion;
	}

	const float approachLimit = alignHome ? config.homeApproachTolerance : config.approachTolerance;
	// Keep fast straight travel, but tighten its corridor before passing beside the target.
	const float corridor = fminf(approachLimit,
		fmaxf(0.5f * config.positionTolerance, 0.20f * fabsf(projection)));
	if (fabsf(lateral) <= corridor) {
		const float remaining = fmaxf(0.0f, distance - config.positionTolerance);
		const float speed = fminf(config.maxLinearSpeed,
			sqrtf(2.0f * config.brakingAcceleration * remaining));
		motion.forward = projection >= 0.0f ? speed : -speed;
		return motion;
	}

	motion.turn = clampMotion(config.headingGain * error, config.maxAngularSpeed);
	if (fabsf(error) <= config.driveHeadingLimit) {
		const float remaining = fmaxf(0.0f, distance - config.positionTolerance);
		const float speed = fminf(config.maxLinearSpeed,
			sqrtf(2.0f * config.brakingAcceleration * remaining));
		motion.forward = direction * speed * (1.0f - 0.4f * fabsf(error) / config.driveHeadingLimit);
	}
	return motion;
}

#endif
