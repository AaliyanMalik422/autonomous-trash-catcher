#include <iostream>
#include <math.h>
#include <string.h>
#include "../skid_steer_locomotion/position_control.hpp"
#include "../skid_steer_locomotion/catch_deadline.hpp"

using namespace std;

static int failures = 0;
static int checks = 0;
static const PositionControlConfig config = {
	0.02f, 0.11f, 0.025f, 1.20f, 5.0f, 6.0f, 1.05f, 20.0f, 0.08f
};
static const CatchArea catchArea = {0.05f, 0.10f};

static void expect(bool condition, const char *message) {
	checks++;
	if (!condition) {
		failures++;
		cerr << "FAIL: " << message << '\n';
	}
}

static bool near(float actual, float expected, float tolerance = 0.0001f) {
	return fabsf(actual - expected) <= tolerance;
}

static void checkPositionCases() {
	PositionMotion motion = positionMotion(0.10f, 0.0f, 0.0f, false, config);
	expect(!motion.arrived && motion.turn < 0.0f,
		"10 cm side target must turn instead of being falsely arrived");
	motion = positionMotion(-0.06f, 0.0f, 0.0f, false, config);
	expect(!motion.arrived && motion.turn > 0.0f,
		"nearby left target must not fall into the old close-radius dead zone");
	motion = positionMotion(0.0f, 0.50f, 0.0f, false, config);
	expect(near(motion.forward, 1.20f) && near(motion.turn, 0.0f),
		"straight forward target retains full requested speed");
	motion = positionMotion(0.0f, -0.50f, 0.0f, false, config);
	expect(near(motion.forward, -1.20f) && near(motion.turn, 0.0f),
		"straight backward target must reverse without turning");
	motion = positionMotion(0.10f, 0.20f, 0.0f, false, config);
	expect(motion.forward > 0.0f && motion.turn < 0.0f,
		"approach must correct lateral error before reaching the old stopping line");
	motion = positionMotion(0.019f, 0.015f, 0.0f, false, config);
	expect(!motion.arrived && (motion.forward != 0.0f || motion.turn != 0.0f),
		"two individually small axis errors outside the arrival circle still need motion");
	motion = positionMotion(0.01f, 0.01f, 0.0f, false, config);
	expect(motion.arrived && near(motion.forward, 0.0f) && near(motion.turn, 0.0f),
		"inside arrival circle holds still");
	motion = positionMotion(0.0f, 0.0f, 0.40f, true, config);
	expect(!motion.arrived && near(motion.forward, 0.0f) && motion.turn < 0.0f,
		"HOME still restores heading after reaching its position");
	motion = positionMotion(0.0f, 0.0f, 0.07f, true, config);
	expect(motion.arrived, "HOME accepts its existing heading tolerance");
	motion = positionMotion(0.0f, 0.0f, 0.40f, false, config);
	expect(motion.arrived && near(motion.turn, 0.0f),
		"catch arrival must not turn the basket merely to restore home heading");
	motion = positionMotion(NAN, 0.20f, 0.0f, false, config);
	expect(!motion.arrived && motion.forward == 0.0f && motion.turn == 0.0f,
		"non-finite target produces no motion");
	motion = positionMotion(0.20f, 0.20f, INFINITY, false, config);
	expect(motion.forward == 0.0f && motion.turn == 0.0f,
		"non-finite heading produces no motion");
}

static void checkPath(float targetX, float targetY, float heading) {
	float x = 0.0f, y = 0.0f;
	const float dt = 0.005f;
	bool arrived = false;
	bool stalled = false;
	// Ideal wheel kinematics test convergence only; this is not a hardware timing model.
	for (int i = 0; i < 1600; i++) {
		PositionMotion motion = positionMotion(targetX - x, targetY - y, heading, false, config);
		if (motion.arrived) {
			arrived = true;
			break;
		}
		if (motion.forward == 0.0f && motion.turn == 0.0f) {
			stalled = true;
			break;
		}
		const float left = motion.forward - 0.23f * motion.turn;
		const float right = motion.forward + 0.23f * motion.turn;
		const float peak = fmaxf(fabsf(left), fabsf(right));
		const float scale = peak > 1.20f ? 1.20f / peak : 1.0f;
		const float turn = motion.turn * scale * dt;
		const float travel = motion.forward * scale * dt;
		x -= travel * sinf(heading + 0.5f * turn);
		y += travel * cosf(heading + 0.5f * turn);
		heading = wrapMotionAngle(heading + turn);
	}
	expect(!stalled, "controller must not command zero outside the true arrival circle");
	expect(arrived && hypotf(targetX - x, targetY - y) <= 0.0201f,
		"ideal skid-steer path must finish within 2 cm of the target");
}

static void checkCatchArea() {
	PositionMotion motion = positionMotion(0.049f, 0.099f, 0.0f, false, config, &catchArea);
	expect(motion.arrived && motion.forward == 0.0f && motion.turn == 0.0f,
		"CATCH holds when the target is safely inside the usable opening");
	motion = positionMotion(0.049f, 0.099f, 0.0f, false, config);
	expect(!motion.arrived, "legacy POS retains 2 cm arrival rather than the catch rectangle");
	motion = positionMotion(0.051f, 0.0f, 0.0f, false, config, &catchArea);
	expect(!motion.arrived && motion.turn != 0.0f,
		"CATCH may not stop outside its usable lateral edge");
	motion = positionMotion(0.0f, 0.101f, 0.0f, false, config, &catchArea);
	expect(!motion.arrived && motion.forward > 0.0f,
		"CATCH may not stop outside its usable longitudinal edge");
	motion = positionMotion(-0.09f, 0.04f, 3.14159265358979323846f / 2.0f, false, config, &catchArea);
	expect(motion.arrived, "usable rectangle rotates with the basket heading");
	motion = positionMotion(0.10f, 0.0f, 0.0f, false, config, &catchArea);
	expect(!motion.arrived && motion.forward == 0.0f && motion.turn < 0.0f,
		"nearby lateral catch rotates its long opening instead of translating to center");
	motion = positionMotion(0.11f, 0.0f, -0.60f, false, config, &catchArea);
	expect(!motion.arrived && motion.forward > 0.0f,
		"rotation-only shortcut is excluded beyond the guaranteed longitudinal radius");
}

static float stepSpeed(float current, float target, float limit) {
	return current + fmaxf(-limit, fminf(limit, target - current));
}

static void checkCatchPath(float targetX, float targetY, bool rotationOnly) {
	float x = 0.0f, y = 0.0f, heading = 0.0f, speed = 0.0f, turnRate = 0.0f;
	const float dt = 0.005f;
	bool settled = false;
	float elapsed = 0.0f;
	// Include commanded braking; actual motor lag and skid slip still require a floor check.
	for (int i = 0; i < 1600; i++) {
		PositionMotion motion = positionMotion(targetX - x, targetY - y, heading, false, config, &catchArea);
		if (motion.arrived && fabsf(speed) < 0.0001f && fabsf(turnRate) < 0.0001f) {
			settled = true;
			break;
		}
		const float peak = fmaxf(fabsf(motion.forward - 0.23f * motion.turn),
			fabsf(motion.forward + 0.23f * motion.turn));
		const float scale = peak > 1.20f ? 1.20f / peak : 1.0f;
		speed = stepSpeed(speed, motion.forward * scale, 25.0f * dt);
		turnRate = stepSpeed(turnRate, motion.turn * scale, 80.0f * dt);
		x -= speed * dt * sinf(heading + 0.5f * turnRate * dt);
		y += speed * dt * cosf(heading + 0.5f * turnRate * dt);
		heading = wrapMotionAngle(heading + turnRate * dt);
		elapsed += dt;
	}
	const float dx = targetX - x, dy = targetY - y;
	const float lateral = dx * cosf(heading) + dy * sinf(heading);
	const float longitudinal = -dx * sinf(heading) + dy * cosf(heading);
	expect(settled && fabsf(lateral) <= catchArea.halfWidth + 0.0001f
		&& fabsf(longitudinal) <= catchArea.halfLength + 0.0001f,
		"commanded braking must settle the target inside the usable catch rectangle");
	expect(fabsf(lateral) + 0.04f <= 0.09f + 0.0001f
		&& fabsf(longitudinal) + 0.04f <= 0.145f + 0.0001f,
		"post-braking geometry preserves the configured 4 cm object/error allowance");
	if (rotationOnly) {
		expect(hypotf(x, y) < 0.0001f && elapsed < 0.4f,
			"10 cm lateral catch fits by rotation and braking without a slow centering drive");
	}
}

static void checkDeadlines() {
	CatchState state = {0, 0, false, false};
	expect(updateCatch(state, 1, 600, 1000) == catchAccepted && state.deadlineMs == 1600,
		"new catch sets its first deadline");
	expect(updateCatch(state, 1, 600, 1100) == catchAccepted && state.deadlineMs == 1600,
		"duplicate cannot renew a catch deadline");
	expect(updateCatch(state, 1, 200, 1200) == catchAccepted && state.deadlineMs == 1400,
		"refinement may shorten a catch deadline");
	expect(!expireCatch(state, 1399) && expireCatch(state, 1400) && !state.active,
		"catch ends at its deadline, without an extra control interval grace");
	expect(updateCatch(state, 1, 600, 1410) == catchRejected && !state.active,
		"late duplicate cannot restart an expired catch");
	expect(updateCatch(state, 2, 500, 1500) == catchAccepted, "newer throw can begin after expiry");
	cancelCatch(state);
	expect(updateCatch(state, 2, 500, 1510) == catchRejected && !state.active,
		"STOP, HOME, manual drive or dumping cancellation closes the same throw ID");
	expect(updateCatch(state, 1, 500, 1520) == catchRejected && state.throwId == 2,
		"out-of-order old throws cannot replace a newer mission");
	expect(updateCatch(state, 3, 0, 1600) == catchExpired && !state.active,
		"already-expired new throw requests zero pursuit");
	expect(updateCatch(state, 3, 500, 1610) == catchRejected,
		"zero-duration catch stays closed on a duplicate");
	expect(updateCatch(state, 4, maxCatchRemainingMs + 1, 1700) == catchRejected,
		"excessive lifetime is rejected without changing mission state");
	expect(updateCatch(state, 0, 500, 1700) == catchRejected, "zero throw ID is invalid");
	resetCatch(state);
	expect(updateCatch(state, 1, 500, 1800) == catchAccepted,
		"ZERO starts a new host ID session");
	resetCatch(state);
	expect(updateCatch(state, 1, 100, UINT32_MAX - 49u) == catchAccepted && state.deadlineMs == 50u,
		"deadline addition survives millis rollover");
	expect(!expireCatch(state, 49u) && expireCatch(state, 50u),
		"deadline comparison survives millis rollover");
	resetCatch(state);
	expect(updateCatch(state, UINT32_MAX, 100, 100) == catchAccepted
		&& updateCatch(state, 1, 100, 101) == catchAccepted,
		"positive throw IDs may wrap without accepting an old ID");
	resetCatch(state);
	updateCatch(state, 1, 100, 1000);
	expect(updateCatch(state, 1, 500, 1100) == catchExpired && !state.active,
		"refinement at expiry cannot reopen its catch");
	resetCatch(state);
	updateCatch(state, 42, 500, 1000);
	expect(!closeCatchForId(state, 41, 1010) && state.active && state.throwId == 42,
		"delayed scoped STOP or HOME cannot cancel a newer catch");
	expect(closeCatchForId(state, 42, 1020) && !state.active,
		"scoped terminal command cancels its own catch");
	expect(closeCatchForId(state, 42, 1030),
		"HOME may follow STOP for the same completed throw");
	expect(closeCatchForId(state, 43, 1040) && !state.active && state.throwId == 43,
		"terminal command closes an unseen newer throw before its first target arrives");
	expect(updateCatch(state, 43, 500, 1050) == catchRejected,
		"delayed first target cannot undo an earlier scoped terminal command");
	expect(!closeCatchForId(state, 0, 1060), "scoped terminal command requires a positive ID");
}

static bool parseCatch(const char *text, CatchPacket &packet) {
	char body[128];
	if (strlen(text) >= sizeof(body)) return false;
	strcpy(body, text);
	char *fields[5];
	const int count = splitMotionFields(body, fields, 5);
	return count >= 1 && strcmp(fields[0], "CATCH") == 0 && parseCatchPacket(fields, count, packet);
}

static void checkParsing() {
	CatchPacket packet;
	expect(parseCatch("CATCH,16777217,0.10,-0.20,350", packet)
		&& packet.throwId == 16777217u && near(packet.x, 0.10f) && near(packet.y, -0.20f),
		"catch IDs retain integer precision and signed coordinates parse");
	const char *invalid[] = {
		"CATCH,1,,0.2,350", "CATCH,1,0.1,0.2", "CATCH,1,0.1,0.2,350,9",
		"CATCH,1,nan,0.2,350", "CATCH,1,0.1,inf,350", "CATCH,1,1e999,0.2,350",
		"CATCH,1,0.1junk,0.2,350", "CATCH,-1,0.1,0.2,350", "CATCH,0,0.1,0.2,350",
		"CATCH,4294967296,0.1,0.2,350", "CATCH,1.5,0.1,0.2,350",
		"CATCH,1,0.1,0.2,-5", "CATCH,1,0.1,0.2,350.5", "CATCH,1,0.1,0.2,4001",
		"CATCH,1,0.1,0.2,"
	};
	for (unsigned int i = 0; i < sizeof(invalid) / sizeof(invalid[0]); i++) {
		expect(!parseCatch(invalid[i], packet), "malformed catch must be rejected");
	}
	float value;
	expect(!parseMotionFloat("nan", value) && !parseMotionFloat("inf", value)
		&& !parseMotionFloat("", value) && !parseMotionFloat("0.2oops", value),
		"legacy POS and VEL number parser also rejects invalid values");
	char body[] = "POS,,0.2";
	char *fields[5];
	expect(splitMotionFields(body, fields, 5) == 3 && *fields[1] == 0,
		"empty legacy motion fields remain visible to validation");
}

int main() {
	checkPositionCases();
	checkPath(0.10f, 0.0f, 0.0f);
	checkPath(-0.06f, 0.0f, 0.0f);
	checkPath(0.10f, 0.50f, 0.0f);
	checkPath(-0.10f, -0.50f, 0.0f);
	checkPath(0.0f, -0.50f, 0.0f);
	checkPath(0.30f, 0.20f, 0.70f);
	checkCatchArea();
	checkCatchPath(0.10f, 0.0f, true);
	checkCatchPath(-0.10f, 0.0f, true);
	checkCatchPath(0.0f, 0.50f, false);
	checkCatchPath(0.0f, -0.50f, false);
	checkCatchPath(0.10f, 0.50f, false);
	checkCatchPath(-0.10f, -0.50f, false);
	checkDeadlines();
	checkParsing();
	if (failures) {
		cerr << failures << " of " << checks << " motion controller checks failed\n";
		return 1;
	}
	cout << checks << " motion controller checks passed\n";
	return 0;
}
