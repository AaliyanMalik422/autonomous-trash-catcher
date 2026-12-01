#ifndef CATCH_DEADLINE_HPP
#define CATCH_DEADLINE_HPP

#include <stdint.h>
#include <stdlib.h>
#include <math.h>

const uint32_t maxCatchRemainingMs = 4000;

struct CatchState {
	uint32_t throwId;
	uint32_t deadlineMs;
	bool hasId;
	bool active;
};

enum CatchUpdate {
	catchRejected,
	catchAccepted,
	catchExpired
};

static inline bool catchDeadlinePassed(uint32_t now, uint32_t deadline) {
	return (uint32_t)(now - deadline) < 0x80000000u;
}

static inline void cancelCatch(CatchState &state) {
	state.active = false;
}

static inline void resetCatch(CatchState &state) {
	state.throwId = 0;
	state.deadlineMs = 0;
	state.hasId = false;
	state.active = false;
}

static inline bool expireCatch(CatchState &state, uint32_t now) {
	if (!state.active || !catchDeadlinePassed(now, state.deadlineMs)) return false;
	cancelCatch(state);
	return true;
}

static inline CatchUpdate updateCatch(CatchState &state, uint32_t throwId,
		uint32_t remainingMs, uint32_t now) {
	if (throwId == 0 || remainingMs > maxCatchRemainingMs) return catchRejected;
	if (state.hasId && throwId == state.throwId) {
		if (!state.active) return catchRejected;
		if (expireCatch(state, now)) return catchExpired;
		// A repeated or refined target may shorten the first deadline, never renew it.
		if (remainingMs < (uint32_t)(state.deadlineMs - now)) state.deadlineMs = now + remainingMs;
		if (expireCatch(state, now)) return catchExpired;
		return catchAccepted;
	}
	if (state.hasId && (uint32_t)(throwId - state.throwId) >= 0x80000000u) return catchRejected;
	state.throwId = throwId;
	state.deadlineMs = now + remainingMs;
	state.hasId = true;
	state.active = remainingMs > 0;
	return state.active ? catchAccepted : catchExpired;
}

static inline bool closeCatchForId(CatchState &state, uint32_t throwId, uint32_t now) {
	if (throwId == 0) return false;
	if (state.hasId && throwId == state.throwId) {
		cancelCatch(state);
		return true;
	}
	// Closing an unseen ID also prevents its delayed first target from reopening it.
	return updateCatch(state, throwId, 0, now) == catchExpired;
}

// Preserve empty fields so malformed motion commands cannot silently become zero targets.
static inline int splitMotionFields(char *body, char **fields, int capacity) {
	if (!body || !*body || capacity < 1) return -1;
	int count = 1;
	fields[0] = body;
	for (char *p = body; *p; p++) {
		if (*p != ',') continue;
		if (count >= capacity) return -1;
		*p = 0;
		fields[count++] = p + 1;
	}
	return count;
}

static inline bool parseMotionFloat(const char *text, float &value) {
	if (!text || !*text) return false;
	char *end = nullptr;
	value = strtof(text, &end);
	return end != text && *end == 0 && isfinite(value);
}

static inline bool parseMotionUnsigned(const char *text, uint32_t &value) {
	if (!text || !*text) return false;
	value = 0;
	for (const char *p = text; *p; p++) {
		if (*p < '0' || *p > '9') return false;
		const uint32_t digit = (uint32_t)(*p - '0');
		if (value > (UINT32_MAX - digit) / 10u) return false;
		value = value * 10u + digit;
	}
	return true;
}

struct CatchPacket {
	uint32_t throwId;
	float x;
	float y;
	uint32_t remainingMs;
};

static inline bool parseCatchPacket(char **fields, int count, CatchPacket &packet) {
	return count == 5 && parseMotionUnsigned(fields[1], packet.throwId) && packet.throwId != 0
		&& parseMotionFloat(fields[2], packet.x) && parseMotionFloat(fields[3], packet.y)
		&& parseMotionUnsigned(fields[4], packet.remainingMs) && packet.remainingMs <= maxCatchRemainingMs;
}

#endif
