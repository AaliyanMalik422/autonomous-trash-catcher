/*
 * Autonomous Trash Catching Robot - Skid-steer drive + WiFi joystick (ESP32 + 2x BTS7960)
 *
 * WiFi: the ESP32 makes its own network. Connect your phone to it, open
 * http://192.168.4.1 in the browser and drive with the on-screen joystick.
 * HTTP: uses the ESP-IDF httpd server (its own task). The Arduino server handles ONE client at a
 *       time, and an idle browser socket froze it for seconds -> 'no link'. This one cannot freeze.
 * PC LINK: the computer (OpenCV / trajectory code) talks to the car over WiFi (UDP port 4210)
 * with the same text commands as the serial firmware:
 *     <VEL,vx,vy,w>  <POS,x,y>  <CATCH,id,x,y,remaining_ms>  <HOME[,id]>  <STOP[,id]>  <ZERO>  <PING>
 *   x right [m], y forward [m] (relative to the ZERO point), w [rad/s] CCW. vx is ignored.
 *   Replies: <ACK,CMD>, <ACK,CATCH,id>, <CAPS,CATCH1>, <ODO,x,y,vx,vy,theta> every 50 ms.
 *   Position control: if the target is near the car's own driving line it just drives
 *   forward/back; otherwise it turns toward it (reverse allowed) and drives.
 * The phone arrow-button page still works for manual driving.
 * BIN: MG996R tilts the bin, two small servos open the rear gate, two HC-SR04 sensors
 *      (fill level + rear clearance). Commands: <DUMP> <FILL> <TILT,deg> <GATE,0|1>.
 *      Phone test page: http://192.168.4.1/bin
 *      AUTO DUMP: when the fill sensor sees trash closer than FULL_CM for FULL_CONFIRM_MS,
 *      and the car is stopped (not on a <POS> mission) and nothing is behind it, the
 *      dump sequence starts by itself. <AUTO,0|1> or the /bin page switches it off/on.
 * FINAL: arrow-button page (hold to move, STOP in the middle) with live wheel speeds,
 *        calibrated constants, side trim. Use THIS file only.
 * Also: control loop runs in its own task (a slow WiFi client can no longer freeze the
 *     motors), optional router (STA) mode, and a UDP port for a computer / OpenCV.
 *
 * Works with ESP32 Arduino core 2.x and 3.x (ledc API differences handled below).
 *
 * Body frame / sign convention:
 *   y_velocity     [m/s]   + = FORWARD
 *   rotation_speed [rad/s] + = counter-clockwise (viewed from above)
 *   x_velocity is accepted but IGNORED (normal wheels cannot strafe).
 *
 * Hardware:
 *   LEFT  BTS7960 drives FL + RL motors in parallel   RPWM=25  LPWM=26
 *   RIGHT BTS7960 drives FR + RR motors in parallel   RPWM=32  LPWM=33
 *   BTS VCC, R_EN, L_EN -> 3V3.  R_IS / L_IS unconnected.
 *   Encoders (A / B): FL 34/35, FR 36/39, RL 16/17, RR 14/5
 *
 * Control: slew limiter -> side kinematics -> PI per side (average of the two
 * encoders on that side) -> PWM.
 *
 * FIRST TIME: set USE_ENCODERS 0, wheels off the ground, and drive from the phone.
 * Then use ENCODER_TEST 1 to check the encoder signs before closing the loop.
 */

#include <Arduino.h>
#include <math.h>
#include <string.h>
#include <stdlib.h>
#include <esp_system.h>
#include <WiFi.h>
#include <WiFiUdp.h>
#include <esp_http_server.h>
#include "position_control.hpp"
#include "catch_deadline.hpp"

// ============================ CONFIGURATION =================================

#define USE_ENCODERS 1      // 1 = closed-loop speed PI, 0 = open loop
#define ENCODER_TEST 0      // 1 = motors off, print raw encoder counts (needs USE_ENCODERS 1)
#define DEBUG_PRINT  0      // 1 = print target / measured side speeds
#define PAIRING_TEST 0      // 1 = drive LEFT then RIGHT board alone, print which encoders respond (needs USE_ENCODERS 1)
#define USE_BIN_SERVOS  1   // 0 = servo code completely off (troubleshooting)
#define USE_BIN_SENSORS 0   // 1 = read the ultrasonic sensors (only after wiring them WITH the 1k/2k divider); 0 = off

#if !USE_ENCODERS
  #error "PC link (odometry / position control) needs USE_ENCODERS 1"
#endif
#if ENCODER_TEST && !USE_ENCODERS
  #error "ENCODER_TEST needs USE_ENCODERS 1"
#endif

// ---- PWM (ledc) ----
constexpr uint32_t PWM_FREQ_HZ  = 20000;
constexpr uint8_t  PWM_RES_BITS = 10;
constexpr uint32_t PWM_MAX      = (1u << PWM_RES_BITS) - 1;
constexpr float    MIN_DUTY     = 0.26f;   // duty to overcome 4WD skid-steer stiction on floor
constexpr float    MAX_DUTY     = 1.0f;    // lower (e.g. 0.8) to cap motor current

// ---- Geometry ----
constexpr float WHEEL_RADIUS_M = 0.0425f;  // 85 mm wheel
// Half the distance between the left and right wheel lines. Skid steer scrubs, so
// the effective value is larger than the real one; tune until a commanded spin
// turns the robot by the expected angle.
constexpr float HALF_TRACK     = 0.23f;   // calibrated from spin test (geometric 0.127; skid steer scrubs)

// ---- Performance limits ----
constexpr float MAX_WHEEL_MPS  = 1.2f;     // wheel surface speed at full duty, loaded
constexpr float MAX_LIN_ACCEL  = 25.0f;    // m/s^2 (reach full 1.20 m/s in 48 ms)
constexpr float MAX_LIN_DECEL  = 25.0f;    // m/s^2
constexpr float MAX_ANG_ACCEL  = 80.0f;    // rad/s^2

// ---- Control loop ----
constexpr uint32_t CONTROL_PERIOD_US = 5000;   // 200 Hz
constexpr uint32_t CMD_TIMEOUT_MS    = 250;    // no command for this long -> ramp to stop (WiFi jitter tolerance)

// ---- Position control (<POS,x,y>) ----
constexpr float    POS_TOL_M       = 0.02f;   // arrived when closer than this
constexpr float    LAT_TOL_M       = 0.11f;   // maximum approach corridor; narrows near target, never an arrival tolerance
constexpr float    POS_MAX_V       = 1.20f;   // m/s while going to a point (full MAX_WHEEL_MPS)
constexpr float    POS_MAX_W       = 5.0f;    // rad/s while turning toward a point
constexpr float    K_HEAD          = 6.0f;    // turn rate per radian of heading error
constexpr float    HEAD_DRIVE_RAD  = 1.05f;   // curve while moving below ~60 deg instead of pausing to spin in place
constexpr uint32_t POS_TIMEOUT_MS  = 4000;    // no new <POS>/<HOME> for this long -> stop
constexpr PositionControlConfig POSITION_CONTROL = {
	POS_TOL_M, LAT_TOL_M, 0.025f, POS_MAX_V, POS_MAX_W,
	K_HEAD, HEAD_DRIVE_RAD, 0.80f * MAX_LIN_DECEL, 0.08f
};
// Usable opening assumes its center is over the odometry origin, long side forward.
constexpr CatchArea CATCH_AREA = {0.05f, 0.10f}; // leaves 4 cm side / 4.5 cm length margin in the 18 x 29 cm opening
constexpr float KP = 0.6f;
constexpr float KI = 4.0f;
constexpr float I_LIMIT = 0.5f;
constexpr float VEL_FILTER_ALPHA = 0.4f;

// ---- Encoders ----
// JGB37-520 listing: 20 PPR. Counts = PPR * 2 (A edge both ways) * gear ratio.
// 20 * 2 * 18 = 720 assumes an 18:1 gearbox. CALIBRATE: turn one wheel exactly one
// revolution by hand with ENCODER_TEST 1 and use the number it prints.
constexpr float ENC_COUNTS_PER_WHEEL_REV = 660.0f;   // confirmed by hand (30:1, 11 PPR x 2 edges)

// ---- Pins ----
enum Side  : uint8_t { LEFT = 0, RIGHT = 1, NUM_SIDES = 2 };
enum Wheel : uint8_t { FL = 0, FR = 1, RL = 2, RR = 3, NUM_WHEELS = 4 };

struct SidePins { uint8_t rpwm, lpwm, chR, chL; };
constexpr SidePins SIDE[NUM_SIDES] = {
  /* LEFT  */ {32, 33, 2, 3},   // this board drives the FL + RL motors (pairing test)
  /* RIGHT */ {25, 26, 0, 1},   // this board drives the FR + RR motors
};

struct EncPins { uint8_t a, b; };
constexpr EncPins ENC[NUM_WHEELS] = {
  /* FL */ {34, 35},
  /* FR */ {36, 39},
  /* RL */ {16, 17},
  /* RR */ {14,  5},
};

// Flip if a side spins the wrong way for a positive command (mirrored mounting)
constexpr bool MOTOR_INVERT[NUM_SIDES]  = { false, true };

// Straight-line trim. Car veers LEFT -> lower RIGHT (e.g. 0.98). Car veers RIGHT -> lower LEFT.
constexpr float SIDE_TRIM[NUM_SIDES] = { 1.00f, 0.98f };   // LEFT, RIGHT
// Flip if a wheel's encoder count goes DOWN when that wheel turns "forward" by hand
constexpr bool ENC_INVERT[NUM_WHEELS]   = { false, true, false, true };

// ============================== LEDC WRAPPER ================================

#if defined(ESP_ARDUINO_VERSION_MAJOR) && (ESP_ARDUINO_VERSION_MAJOR >= 3)
  #define PWM_ATTACH(pin, ch)      ledcAttachChannel((pin), PWM_FREQ_HZ, PWM_RES_BITS, (ch))
  #define PWM_WRITE(pin, ch, duty) ledcWrite((pin), (duty))
#else
  #define PWM_ATTACH(pin, ch)      do { ledcSetup((ch), PWM_FREQ_HZ, PWM_RES_BITS); ledcAttachPin((pin), (ch)); } while (0)
  #define PWM_WRITE(pin, ch, duty) ledcWrite((ch), (duty))
#endif

// ================================ STATE =====================================

static float tgtY = 0, tgtW = 0;     // requested chassis velocity (desaturated)
static float curY = 0, curW = 0;     // slew-limited velocity actually applied
static uint32_t lastCmdMs  = 0;
static uint32_t lastCtrlUs = 0;

static portMUX_TYPE stateMux = portMUX_INITIALIZER_UNLOCKED;
static const char *bootReason = "unknown";

enum Mode : uint8_t { MODE_VEL = 0, MODE_POS = 1 };
static volatile Mode mode = MODE_VEL;
static float odoX = 0, odoY = 0, odoTh = 0;     // m, m, rad (theta CCW from +Y)
static float odoVx = 0, odoVy = 0;
static float posTx = 0, posTy = 0;
static uint32_t lastPosMs = 0;
static volatile bool posAlignHome = false;
static CatchState catchState = {0, 0, false, false}; // protected by stateMux; cancelled IDs stay closed
static volatile bool binBusy = false;      // true while a dump sequence runs (car is held still)

static float integ[NUM_SIDES]    = {0};
static float measNorm[NUM_SIDES] = {0};
static float dbgTarget[NUM_SIDES] = {0};

#if USE_ENCODERS
static volatile int32_t encCount[NUM_WHEELS] = {0};
static int32_t lastCount[NUM_WHEELS] = {0};

static inline void IRAM_ATTR encTick(uint8_t i) {
  int a = digitalRead(ENC[i].a);
  int b = digitalRead(ENC[i].b);
  int step = (a == b) ? 1 : -1;
  encCount[i] += ENC_INVERT[i] ? -step : step;
}
static void IRAM_ATTR encISR0() { encTick(0); }
static void IRAM_ATTR encISR1() { encTick(1); }
static void IRAM_ATTR encISR2() { encTick(2); }
static void IRAM_ATTR encISR3() { encTick(3); }

// GPIO 34-39 are input-only and have no internal pull-ups
static void encPinMode(uint8_t p) {
  pinMode(p, (p >= 34 && p <= 39) ? INPUT : INPUT_PULLUP);
}
#endif

// ============================ LOW-LEVEL MOTOR ===============================

// u in [-1, 1]. Forward drives RPWM, reverse drives LPWM.
// u == 0 -> both PWM at 0 with EN high = motor terminals shorted to GND = BRAKE.
static void driveSide(uint8_t s, float u) {
  u = constrain(u, -1.0f, 1.0f);
  if (MOTOR_INVERT[s]) u = -u;

  const float mag = fabsf(u);
  uint32_t duty = 0;
  if (mag > 0.01f) {
    float d = MIN_DUTY + (1.0f - MIN_DUTY) * mag;
    if (d > MAX_DUTY) d = MAX_DUTY;
    duty = (uint32_t)(d * PWM_MAX);
  }

  if (u > 0) {
    PWM_WRITE(SIDE[s].lpwm, SIDE[s].chL, 0);
    PWM_WRITE(SIDE[s].rpwm, SIDE[s].chR, duty);
  } else {
    PWM_WRITE(SIDE[s].rpwm, SIDE[s].chR, 0);
    PWM_WRITE(SIDE[s].lpwm, SIDE[s].chL, duty);
  }
}

// ============================ SKID-STEER KINEMATICS =========================

// Chassis velocity -> left/right wheel surface speeds [m/s]
static void inverseKinematics(float y, float w, float out[NUM_SIDES]) {
  out[LEFT]  = y - HALF_TRACK * w;
  out[RIGHT] = y + HALF_TRACK * w;
}

// Scale the command so neither side exceeds MAX_WHEEL_MPS (keeps the turn ratio)
static void desaturate(float &y, float &w) {
  float v[NUM_SIDES];
  inverseKinematics(y, w, v);
  const float peak = fmaxf(fabsf(v[LEFT]), fabsf(v[RIGHT]));
  if (peak > MAX_WHEEL_MPS) {
    const float s = MAX_WHEEL_MPS / peak;
    y *= s; w *= s;
  }
}

// ========================= ACCELERATION LIMITER =============================

static void slewScalar(float &c, float t, float maxRate, float dt) {
  const float maxStep = maxRate * dt;
  const float d = t - c;
  if (d > maxStep) c += maxStep;
  else if (d < -maxStep) c -= maxStep;
  else c = t;
}

// ============================ CONTROL STEP ==================================

static float wrapPi(float a) {
	return wrapMotionAngle(a);
}

// Use one pose snapshot. Forward = (-sin heading, cos heading).
static void positionStep(float dx, float dy, float heading, bool alignHome, bool catching, float &outY, float &outW) {
	const PositionMotion motion = positionMotion(dx, dy, heading, alignHome, POSITION_CONTROL,
		catching ? &CATCH_AREA : nullptr);
	outY = motion.forward;
	outW = motion.turn;
}

static void controlStep(float dt) {
  // 0) Measure wheels + integrate odometry (exact distances from the encoder counts)
  float wheelDist[NUM_WHEELS];
  for (uint8_t i = 0; i < NUM_WHEELS; i++) {
    const int32_t c = encCount[i];
    wheelDist[i] = (float)(c - lastCount[i]) / ENC_COUNTS_PER_WHEEL_REV * (2.0f * PI * WHEEL_RADIUS_M);
    lastCount[i] = c;
  }
  const float dL = 0.5f * (wheelDist[FL] + wheelDist[RL]);
  const float dR = 0.5f * (wheelDist[FR] + wheelDist[RR]);
  const float dS = 0.5f * (dL + dR);
  const float dTh = (dR - dL) / (2.0f * HALF_TRACK);

  portENTER_CRITICAL(&stateMux);
  const float thMid = odoTh + 0.5f * dTh;
  odoX  += -dS * sinf(thMid);
  odoY  +=  dS * cosf(thMid);
  odoTh = wrapPi(odoTh + dTh);
  const uint32_t nowMs = millis();
  if (binBusy || expireCatch(catchState, nowMs)
      || (mode == MODE_POS && nowMs - lastPosMs > POS_TIMEOUT_MS)) {
    cancelCatch(catchState);
    mode = MODE_VEL;
    tgtY = tgtW = 0;
    lastCmdMs = nowMs;
  }
  const Mode curMode = mode;
  const float snapTx = posTx, snapTy = posTy;
  const float snapX = odoX, snapY = odoY, snapTh = odoTh;
  const bool snapAlignHome = posAlignHome;
  const bool snapCatching = catchState.active;
  portEXIT_CRITICAL(&stateMux);

  const float sideMps[NUM_SIDES] = { dL / dt, dR / dt };

  // 1) Position mode computes the velocity target locally without racing Core 0 state
  float ty = 0, tw = 0;
  if (curMode == MODE_POS) {
    positionStep(snapTx - snapX, snapTy - snapY, snapTh, snapAlignHome, snapCatching, ty, tw);
    desaturate(ty, tw);
  } else {
    // Failsafe: stale velocity command -> target zero (still decelerates through the limiter)
    portENTER_CRITICAL(&stateMux);
    ty = tgtY; tw = tgtW;
    const uint32_t cmdMs = lastCmdMs;
    portEXIT_CRITICAL(&stateMux);
    if (millis() - cmdMs > CMD_TIMEOUT_MS) { ty = tw = 0; }
  }

  // 2) Acceleration limiting on the chassis velocity
  slewScalar(curY, ty, (fabsf(ty) < fabsf(curY)) ? MAX_LIN_DECEL : MAX_LIN_ACCEL, dt);
  slewScalar(curW, tw, MAX_ANG_ACCEL, dt);

  // 3) Kinematics -> side speeds
  float v[NUM_SIDES];
  inverseKinematics(curY, curW, v);
  v[LEFT]  *= SIDE_TRIM[LEFT];
  v[RIGHT] *= SIDE_TRIM[RIGHT];

  // 4) Per-side speed control + PWM
  for (uint8_t s = 0; s < NUM_SIDES; s++) {
    const float targetNorm = v[s] / MAX_WHEEL_MPS;   // -1..1
    dbgTarget[s] = v[s];

    measNorm[s] += VEL_FILTER_ALPHA * ((sideMps[s] / MAX_WHEEL_MPS) - measNorm[s]);

    const float err = targetNorm - measNorm[s];
    if (fabsf(targetNorm) < 0.01f && fabsf(measNorm[s]) < 0.05f) {
      integ[s] = 0;                                  // at rest: no residual drive
    } else {
      integ[s] = constrain(integ[s] + KI * err * dt, -I_LIMIT, I_LIMIT);
    }
    driveSide(s, targetNorm + KP * err + integ[s]);
  }

  // 5) Filtered world-frame velocity for <ODO>
  const float vf = 0.5f * (measNorm[LEFT] + measNorm[RIGHT]) * MAX_WHEEL_MPS;
  portENTER_CRITICAL(&stateMux);
  odoVx = -vf * sinf(odoTh);
  odoVy =  vf * cosf(odoTh);
  portEXIT_CRITICAL(&stateMux);
}

// ================================ PUBLIC API ================================

void robotBegin() {
  for (uint8_t s = 0; s < NUM_SIDES; s++) {
    PWM_ATTACH(SIDE[s].rpwm, SIDE[s].chR);
    PWM_ATTACH(SIDE[s].lpwm, SIDE[s].chL);
    PWM_WRITE(SIDE[s].rpwm, SIDE[s].chR, 0);
    PWM_WRITE(SIDE[s].lpwm, SIDE[s].chL, 0);
  }
#if USE_ENCODERS
  void (*isr[NUM_WHEELS])() = { encISR0, encISR1, encISR2, encISR3 };
  for (uint8_t i = 0; i < NUM_WHEELS; i++) {
    encPinMode(ENC[i].a);
    encPinMode(ENC[i].b);
    attachInterrupt(digitalPinToInterrupt(ENC[i].a), isr[i], CHANGE);
  }
#endif
  lastCtrlUs = micros();
  lastCmdMs  = millis();
}

// Runs one control step if the fixed period has elapsed. Safe to call every loop().
void motionUpdate() {
  const uint32_t now = micros();
  const uint32_t dtUs = now - lastCtrlUs;
  if (dtUs < CONTROL_PERIOD_US) return;
  lastCtrlUs = now;
  controlStep(fminf(dtUs * 1e-6f, 0.05f));
}

/**
 * Command the robot.
 *   x_velocity     ignored (kept so existing code compiles)
 *   y_velocity     [m/s]   + = forward
 *   rotation_speed [rad/s] + = counter-clockwise
 */
void moveRobot(float x_velocity, float y_velocity, float rotation_speed) {
  (void)x_velocity;
  if (!isfinite(y_velocity) || !isfinite(rotation_speed)) return;
  desaturate(y_velocity, rotation_speed);
  portENTER_CRITICAL(&stateMux);
  if (binBusy) { y_velocity = 0; rotation_speed = 0; }
  mode = MODE_VEL;
  cancelCatch(catchState);
  tgtY = y_velocity; tgtW = rotation_speed;
  lastCmdMs = millis();
  portEXIT_CRITICAL(&stateMux);
}

void stopRobot() { moveRobot(0, 0, 0); }

// ================================ WIFI ======================================

// Router mode: fill in your 2.4 GHz WiFi name + password (the ESP32 has NO 5 GHz).
// Leave STA_SSID empty to make the ESP32 create its own network instead.
constexpr char STA_SSID[] = "";
constexpr char STA_PASS[] = "";
constexpr uint16_t UDP_PORT = 4210;        // computer sends "y,w" here (both -1..1)

constexpr char AP_SSID[] = "Trashy";
constexpr char AP_PASS[] = "12345678";     // at least 8 characters; change it
constexpr uint8_t AP_CHANNEL = 1;          // fixed WiFi channel: try 1, 6 or 11 and keep the most stable one
constexpr uint8_t AP_MAX_CLIENTS = 3;      // phone + laptop + spare
constexpr float WIFI_MAX_Y = 1.0f;         // joystick full forward  [m/s]
constexpr float WIFI_MAX_W = 3.0f;         // full turn button [rad/s] at 100% speed

// ---- HTTP server: ESP-IDF httpd runs in its own task and handles several sockets at once ----
static httpd_handle_t httpd = nullptr;

static esp_err_t sendText(httpd_req_t *r, const char *type, const char *body) {
  httpd_resp_set_type(r, type);
  httpd_resp_set_hdr(r, "Cache-Control", "no-store");
  return httpd_resp_send(r, body, HTTPD_RESP_USE_STRLEN);
}

// Reads ?key=value from the request URL. Returns false when the key is missing.
static bool queryArg(httpd_req_t *r, const char *key, char *out, size_t n) {
  char q[96];
  if (httpd_req_get_url_query_str(r, q, sizeof(q)) != ESP_OK) return false;
  return httpd_query_key_value(q, key, out, n) == ESP_OK;
}

static bool queryFloat(httpd_req_t *r, const char *key, float &v) {
  char t[24];
  if (!queryArg(r, key, t, sizeof(t))) return false;
  v = (float)atof(t);
  return true;
}

static const char PAGE[] PROGMEM = R"rawliteral(
<!DOCTYPE html><html><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,user-scalable=no">
<style>
body{margin:0;background:#111;color:#eee;font-family:sans-serif;text-align:center;touch-action:none;user-select:none;-webkit-user-select:none}
.pad{display:grid;grid-template-columns:repeat(3,92px);grid-template-rows:repeat(3,92px);gap:10px;justify-content:center;margin:18px auto}
.b{background:#333;border-radius:16px;font-size:34px;display:flex;align-items:center;justify-content:center;touch-action:none}
.b.on{background:#4a9}
</style></head><body>
<h3>Trashy</h3>
<div class="pad">
<div class="b" id="bu" style="grid-column:2;grid-row:1">&#9650;&#xFE0E;</div>
<div class="b" id="bl" style="grid-column:1;grid-row:2">&#9664;&#xFE0E;</div>
<div class="b" id="bs" style="grid-column:2;grid-row:2;background:#a33;font-size:20px">STOP</div>
<div class="b" id="br" style="grid-column:3;grid-row:2">&#9654;&#xFE0E;</div>
<div class="b" id="bd" style="grid-column:2;grid-row:3">&#9660;&#xFE0E;</div>
</div>
Speed <input type="range" id="spd" min="20" max="100" value="60"> <span id="sv">60%</span>
<div id="st">ready</div>
<div id="info" style="font-size:14px;margin-top:8px">tap here to reset peak</div>
<div id="diag" style="font-size:12px;color:#9ab;margin-top:6px">boot: ...</div>
<a href="/bin" style="color:#8cf;font-size:14px">bin controls</a>
<script>
const pressed=new Set();
let busy=false, peak=0, fails=0;
const spd=document.getElementById('spd'), sv=document.getElementById('sv'),
      st=document.getElementById('st'), info=document.getElementById('info'),
      diag=document.getElementById('diag');
spd.oninput=()=>{sv.textContent=spd.value+'%';};
function req(url){
  const ctl=new AbortController();
  const to=setTimeout(()=>ctl.abort(),500);
  return fetch(url,{signal:ctl.signal,cache:'no-store'}).finally(()=>clearTimeout(to));
}
function send(){
  if(busy)return; busy=true;
  let fy=0,fx=0;
  if(pressed.has('u'))fy+=1; if(pressed.has('d'))fy-=1;
  if(pressed.has('r'))fx+=1; if(pressed.has('l'))fx-=1;
  const s=spd.value/100;
  req('/drive?y='+(fy*s).toFixed(2)+'&w='+(-fx*s).toFixed(2))
    .then(()=>{fails=0;st.textContent='connected';})
    .catch(()=>{fails++;if(fails>=3)st.textContent='no link';})
    .finally(()=>{busy=false;});
}
function flush(){ if(busy){setTimeout(flush,20);} else send(); }
[['bu','u'],['bd','d'],['bl','l'],['br','r']].forEach(([id,k])=>{
  const el=document.getElementById(id);
  el.addEventListener('pointerdown',e=>{e.preventDefault();el.setPointerCapture(e.pointerId);pressed.add(k);el.classList.add('on');send();});
  const up=()=>{pressed.delete(k);el.classList.remove('on');flush();};
  el.addEventListener('pointerup',up);
  el.addEventListener('pointercancel',up);
  el.addEventListener('lostpointercapture',up);
});
function stopAll(){
  pressed.clear();
  document.querySelectorAll('.b').forEach(x=>x.classList.remove('on'));
  flush();
}
document.getElementById('bs').addEventListener('pointerdown',stopAll);
window.addEventListener('blur',stopAll);
document.addEventListener('visibilitychange',()=>{if(document.hidden)stopAll();});
setInterval(()=>{if(pressed.size)send();},80);

info.onclick=()=>{peak=0;};
setInterval(()=>{
  req('/status').then(r=>r.text()).then(t=>{
    const p=t.split(',');
    const a=p.slice(0,4).map(Number);
    const v=(Math.abs(a[1])+Math.abs(a[3]))/2;
    if(v>peak)peak=v;
    info.textContent='L '+a[1].toFixed(2)+'  R '+a[3].toFixed(2)+'  peak '+peak.toFixed(2)+' m/s';
    if(p.length>=6)diag.textContent='up '+p[4]+'s | boot: '+p[5];
  }).catch(()=>{});
},1000);
</script></body></html>
)rawliteral";

static esp_err_t handleRoot(httpd_req_t *r) { return sendText(r, "text/html", PAGE); }

static WiFiUDP udp;

// y, w normalised to -1..1  (w + = counter-clockwise)
static void applyDrive(float y, float w) {
  y = constrain(y, -1.0f, 1.0f) * WIFI_MAX_Y;
  w = constrain(w, -1.0f, 1.0f) * WIFI_MAX_W;
  moveRobot(0.0f, y, w);
}

// ================================ BIN SYSTEM ================================
// MG996R tilts the bin, two small servos open the rear gate (doors mirror each other),
// two HC-SR04 sensors: fill level (looks down into the bin) and rear clearance.
// Troubleshooting: set USE_BIN_SERVOS / USE_BIN_SENSORS to 0 at the top to switch parts off.

constexpr uint8_t PIN_TILT = 18, PIN_GATE_L = 19, PIN_GATE_R = 23;
constexpr uint8_t PIN_FILL_TRIG = 21, PIN_FILL_ECHO = 22;
constexpr uint8_t PIN_REAR_TRIG = 4,  PIN_REAR_ECHO = 13;

// ---- CALIBRATE THESE with http://192.168.4.1/bin (servo degrees) ----
constexpr int   TILT_LEVEL_DEG = 20,  TILT_DUMP_DEG  = 75;     // bin flat / bin tilted
constexpr int   GATE_L_CLOSED  = 20,  GATE_L_OPEN    = 100;
constexpr int   GATE_R_CLOSED  = 160, GATE_R_OPEN    = 80;     // mirrored door
// Never drive a servo into its end stop: the plastic gears slip there.
constexpr float SERVO_MIN_DEG  = 15.0f, SERVO_MAX_DEG = 165.0f;
constexpr float SERVO_DPS[3]   = { 120.0f, 250.0f, 250.0f };   // max speed: tilt, gate L, gate R [deg/s]
constexpr uint32_t GATE_SETTLE_MS = 300;    // wait after the doors open before tilting
constexpr uint32_t DUMP_HOLD_MS   = 1500;   // time the bin stays tilted
constexpr bool  REAR_CHECK     = true;      // refuse to dump if something is right behind the car
constexpr float REAR_CLEAR_CM  = 15.0f;

// Servos get NO pulses (limp, no current) until the first bin command, so driving is never
// affected by them. Set true to energise them 3 s after boot (holds the gates shut while driving).
constexpr bool SERVOS_LIVE_AT_BOOT = false;

// ---- AUTO DUMP: OFF until the fill sensor reads correctly (check it on /bin) ----
constexpr bool     AUTO_DUMP_DEFAULT = false;
constexpr float    FULL_CM           = 8.0f;     // trash closer than this to the sensor = bin full
constexpr float    FULL_HYST_CM      = 3.0f;     // must read farther than FULL_CM + this to re-arm after a dump
constexpr uint32_t FULL_CONFIRM_MS   = 1500;     // must stay "full" this long (ignores falling trash)
constexpr uint32_t AUTO_COOLDOWN_MS  = 15000;    // minimum time between automatic dumps

#if defined(ESP_ARDUINO_VERSION_MAJOR) && (ESP_ARDUINO_VERSION_MAJOR >= 3)
  #define SERVO_ATTACH(pin, ch)      ledcAttachChannel((pin), 50, 16, (ch))
  #define SERVO_WRITE(pin, ch, duty) ledcWrite((pin), (duty))
#else
  #define SERVO_ATTACH(pin, ch)      do { ledcSetup((ch), 50, 16); ledcAttachPin((pin), (ch)); } while (0)
  #define SERVO_WRITE(pin, ch, duty) ledcWrite((ch), (duty))
#endif

struct Servo { uint8_t pin, ch; float cur, tgt; };
static Servo sv[3] = {
  { PIN_TILT,   4, (float)TILT_LEVEL_DEG, (float)TILT_LEVEL_DEG },
  { PIN_GATE_L, 5, (float)GATE_L_CLOSED,  (float)GATE_L_CLOSED  },
  { PIN_GATE_R, 6, (float)GATE_R_CLOSED,  (float)GATE_R_CLOSED  },
};

enum BinState : uint8_t { B_IDLE, B_OPEN, B_TILT, B_HOLD, B_DOWN, B_CLOSE };
static volatile BinState binState = B_IDLE;
static volatile bool binDoneFlag = false;
static volatile bool autoDump = AUTO_DUMP_DEFAULT;
static volatile bool autoNoticeFlag = false;
static volatile bool servosWake = SERVOS_LIVE_AT_BOOT;
static volatile uint32_t servosWakeAt = 0;
static void wakeServos() { if (!servosWake) { servosWakeAt = millis(); servosWake = true; } }
static uint32_t binT0 = 0;
static volatile float fillCm = -1, rearCm = -1;   // -1 = no echo

static void servoOut(uint8_t i) {
  const float d = constrain(sv[i].cur, SERVO_MIN_DEG, SERVO_MAX_DEG);
  const uint32_t us = 600 + (uint32_t)(d * 1800.0f / 180.0f);   // 600-2400 us
  SERVO_WRITE(sv[i].pin, sv[i].ch, us * 65535UL / 20000UL);
}

static void binBegin() {
#if USE_BIN_SERVOS
  // Attach only. No pulses yet, so the servos stay limp until binUpdate() powers them up one by one.
  for (uint8_t i = 0; i < 3; i++) SERVO_ATTACH(sv[i].pin, sv[i].ch);
#endif
#if USE_BIN_SENSORS
  pinMode(PIN_FILL_TRIG, OUTPUT); pinMode(PIN_FILL_ECHO, INPUT_PULLDOWN);   // pull-down: a missing sensor reads
  pinMode(PIN_REAR_TRIG, OUTPUT); pinMode(PIN_REAR_ECHO, INPUT_PULLDOWN);   // as 'no echo', not as random noise
#endif
}

static bool servosAtTarget() {
  for (uint8_t i = 0; i < 3; i++) if (fabsf(sv[i].cur - sv[i].tgt) > 0.5f) return false;
  return true;
}

// Non-blocking: slews the servos and runs the dump sequence. Called from controlTask.
static void binUpdate() {
#if USE_BIN_SERVOS
  static uint32_t tPrev = 0;
  static bool live[3] = { false, false, false };
  const uint32_t now = millis();

  // Staggered power-up, one servo every 400 ms (no current surge). Starts at the first bin
  // command, or 3 s after boot if SERVOS_LIVE_AT_BOOT.
  if (servosWake) {
    const uint32_t t0 = servosWakeAt + (SERVOS_LIVE_AT_BOOT ? 3000u : 0u);
    for (uint8_t i = 0; i < 3; i++) {
      if (!live[i] && now >= t0 + 400u * i) { live[i] = true; servoOut(i); }
    }
  }

  if (now - tPrev < 10) return;
  float dt = (now - tPrev) * 0.001f;
  if (dt > 0.1f) dt = 0.1f;
  tPrev = now;

  for (uint8_t i = 0; i < 3; i++) {
    if (!live[i]) continue;
    const float step = SERVO_DPS[i] * dt;
    const float d = sv[i].tgt - sv[i].cur;
    sv[i].cur += (d > step) ? step : ((d < -step) ? -step : d);
    servoOut(i);
  }

  switch (binState) {
    case B_IDLE: break;
    case B_OPEN:                                   // 1) doors open, then 2) tilt
      if (servosAtTarget() && now - binT0 > GATE_SETTLE_MS) {
        sv[0].tgt = TILT_DUMP_DEG; binState = B_TILT; binT0 = now;
      }
      break;
    case B_TILT:
      if (servosAtTarget()) { binState = B_HOLD; binT0 = now; }
      break;
    case B_HOLD:
      if (now - binT0 > DUMP_HOLD_MS) { sv[0].tgt = TILT_LEVEL_DEG; binState = B_DOWN; }
      break;
    case B_DOWN:                                   // 3) bin back down, then 4) doors closed
      if (servosAtTarget()) { sv[1].tgt = GATE_L_CLOSED; sv[2].tgt = GATE_R_CLOSED; binState = B_CLOSE; }
      break;
    case B_CLOSE:
      if (servosAtTarget()) { binState = B_IDLE; binBusy = false; binDoneFlag = true; }
      break;
  }
#endif
}

// 0 = started, 1 = already running / servos off, 2 = car still moving, 3 = something behind the car
static uint8_t binStartDump() {
#if !USE_BIN_SERVOS
  return 1;
#else
  wakeServos();
  if (binBusy) return 1;
  if (fabsf(curY) > 0.03f || fabsf(curW) > 0.1f) return 2;
  if (REAR_CHECK && rearCm > 0 && rearCm < REAR_CLEAR_CM) return 3;
  binBusy = true;
  sv[1].tgt = GATE_L_OPEN; sv[2].tgt = GATE_R_OPEN;
  binState = B_OPEN; binT0 = millis();
  return 0;
#endif
}

// Bounded: never waits longer than about 18 ms in total, even with a missing or stuck sensor.
static float readCm(uint8_t trig, uint8_t echo) {
  digitalWrite(trig, LOW);  delayMicroseconds(2);
  digitalWrite(trig, HIGH); delayMicroseconds(10);
  digitalWrite(trig, LOW);
  const uint32_t t0 = micros();
  while (digitalRead(echo) == LOW)  { if (micros() - t0 > 6000) return -1.0f; }    // wait for the echo to start
  const uint32_t t1 = micros();
  while (digitalRead(echo) == HIGH) { if (micros() - t1 > 12000) return -1.0f; }   // echo length (up to about 2 m)
  return (micros() - t1) * 0.0343f / 2.0f;
}

// Called from loop(): one sensor every 120 ms (alternating, so they never hear each other)
static void ultrasonicPoll() {
#if USE_BIN_SENSORS
  static uint32_t t = 0;
  static bool rear = false;
  if (millis() - t < 120) return;
  t = millis();
  const float d = rear ? readCm(PIN_REAR_TRIG, PIN_REAR_ECHO) : readCm(PIN_FILL_TRIG, PIN_FILL_ECHO);
  volatile float &dst = rear ? rearCm : fillCm;
  dst = (d < 0 || dst < 0) ? d : 0.5f * dst + 0.5f * d;
  rear = !rear;
#endif
}

// Called from loop(): starts the dump by itself when the bin is full
static void autoDumpPoll() {
  static uint32_t belowSince = 0, lastDump = 0;
  static bool armed = true, haveDumped = false;

  if (!autoDump || binBusy) { belowSince = 0; return; }
  const float f = fillCm;
  if (f < 0) { belowSince = 0; return; }                 // no echo: ignore
  if (!armed) {                                           // after a dump: wait until the bin reads empty-ish
    if (f > FULL_CM + FULL_HYST_CM) armed = true;
    return;
  }
  if (f >= FULL_CM) { belowSince = 0; return; }

  const uint32_t now = millis();
  if (!belowSince) belowSince = now;
  if (now - belowSince < FULL_CONFIRM_MS) return;
  if (haveDumped && now - lastDump < AUTO_COOLDOWN_MS) return;
  if (mode != MODE_VEL) return;                           // car is on a <POS> mission: don't interrupt

  if (binStartDump() == 0) {                              // refuses if the car moves or the rear is blocked
    armed = false; haveDumped = true; lastDump = now; belowSince = 0;
    autoNoticeFlag = true;
  }
}

static const char BIN_PAGE[] PROGMEM = R"rawliteral(
<!DOCTYPE html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
body{background:#111;color:#eee;font-family:sans-serif;text-align:center}
input[type=range]{width:90%}
button{font-size:22px;padding:12px 28px;margin:10px;border-radius:12px;border:0;background:#4a9;color:#fff}
</style></head><body>
<h3>Bin test</h3>
Tilt <span id="tv">20</span><br><input type="range" id="t" min="15" max="165" value="20"><br>
Gate L <span id="lv">20</span><br><input type="range" id="l" min="15" max="165" value="20"><br>
Gate R <span id="rv">160</span><br><input type="range" id="r" min="15" max="165" value="160"><br>
<button id="d">DUMP</button>
<button id="a">Auto: ?</button>
<div id="s" style="font-size:16px">...</div>
<a href="/" style="color:#8cf">back to driving</a>
<script>
const $=id=>document.getElementById(id);
function bind(id,vid,key){
  $(id).oninput=()=>{$(vid).textContent=$(id).value;};
  $(id).onchange=()=>{fetch('/servo?'+key+'='+$(id).value).catch(()=>{});};
}
bind('t','tv','t'); bind('l','lv','l'); bind('r','rv','r');
$('a').onclick=()=>{fetch('/auto?toggle=1').catch(()=>{});};
$('d').onclick=()=>{fetch('/dump').then(r=>r.text()).then(t=>{$('s').textContent='dump: '+t;});};
setInterval(()=>{
  fetch('/dist').then(r=>r.text()).then(t=>{
    const a=t.split(',');
    $('s').textContent='fill '+a[0]+' cm   rear '+a[1]+' cm   '+(a[2]=='1'?'RUNNING':'idle');
    $('a').textContent='Auto: '+(a[3]=='1'?'ON':'OFF');
  }).catch(()=>{});
},600);
</script></body></html>
)rawliteral";

static esp_err_t handleBinPage(httpd_req_t *r) { return sendText(r, "text/html", BIN_PAGE); }

static esp_err_t handleServo(httpd_req_t *r) {
  wakeServos();
  if (binBusy) return sendText(r, "text/plain", "busy");
  float v;
  if (queryFloat(r, "t", v)) sv[0].tgt = constrain(v, SERVO_MIN_DEG, SERVO_MAX_DEG);
  if (queryFloat(r, "l", v)) sv[1].tgt = constrain(v, SERVO_MIN_DEG, SERVO_MAX_DEG);
  if (queryFloat(r, "r", v)) sv[2].tgt = constrain(v, SERVO_MIN_DEG, SERVO_MAX_DEG);
  return sendText(r, "text/plain", "ok");
}

static esp_err_t handleDump(httpd_req_t *r) {
  const uint8_t res = binStartDump();
  return sendText(r, "text/plain", res == 0 ? "started" : res == 1 ? "busy" : res == 2 ? "car moving" : "rear blocked");
}

static esp_err_t handleDist(httpd_req_t *r) {
  char b[56];
  snprintf(b, sizeof(b), "%.1f,%.1f,%d,%d", (float)fillCm, (float)rearCm, (int)binBusy, (int)autoDump);
  return sendText(r, "text/plain", b);
}

static esp_err_t handleAuto(httpd_req_t *r) {
  char t[8];
  float v;
  if (queryArg(r, "toggle", t, sizeof(t))) autoDump = !autoDump;
  if (queryFloat(r, "on", v)) autoDump = (v != 0.0f);
  return sendText(r, "text/plain", autoDump ? "auto on" : "auto off");
}

static IPAddress rIP;
static uint16_t  rPort = 0;

static void sendTo(const char *msg) {
  if (!rPort) return;
  udp.beginPacket(rIP, rPort);
  udp.write((const uint8_t *)msg, strlen(msg));
  udp.endPacket();
}

// body = text between '<' and '>' e.g. "POS,0.30,0.00"
static void handleCmd(char *body) {
	char *fields[5];
	const int fieldCount = splitMotionFields(body, fields, 5);
	if (fieldCount < 1) return;
	const char *cmd = fields[0];
	if (!strcmp(cmd, "CATCH")) {
		CatchPacket packet;
		if (!parseCatchPacket(fields, fieldCount, packet)) return;
		const uint32_t now = millis();
		portENTER_CRITICAL(&stateMux);
		const bool available = !binBusy;
		const CatchUpdate result = available
			? updateCatch(catchState, packet.throwId, packet.remainingMs, now) : catchRejected;
		if (result == catchAccepted) {
			posTx = packet.x;
			posTy = packet.y;
			posAlignHome = false;
			lastPosMs = now;
			mode = MODE_POS;
		} else if (result == catchExpired) {
			mode = MODE_VEL;
			tgtY = tgtW = 0;
			lastCmdMs = now;
		}
		portEXIT_CRITICAL(&stateMux);
		if (result == catchAccepted) {
			char reply[40];
			snprintf(reply, sizeof(reply), "<ACK,CATCH,%lu>\n", (unsigned long)packet.throwId);
			sendTo(reply);
		}
		return;
	}
	if (!strcmp(cmd, "HOME") || !strcmp(cmd, "STOP")) {
		uint32_t throwId = 0;
		if (fieldCount > 2 || (fieldCount == 2
			&& (!parseMotionUnsigned(fields[1], throwId) || throwId == 0))) return;
		const uint32_t now = millis();
		portENTER_CRITICAL(&stateMux);
		const bool accepted = fieldCount == 1 || closeCatchForId(catchState, throwId, now);
		if (accepted) {
			cancelCatch(catchState);
			if (!strcmp(cmd, "HOME")) {
				posTx = posTy = 0;
				posAlignHome = true;
				lastPosMs = now;
				mode = MODE_POS;
			} else {
				mode = MODE_VEL;
				tgtY = tgtW = 0;
				lastCmdMs = now;
			}
		}
		portEXIT_CRITICAL(&stateMux);
		if (accepted) {
			char reply[32];
			snprintf(reply, sizeof(reply), "<ACK,%s>\n", cmd);
			sendTo(reply);
		}
		return;
	}
	const int n = fieldCount - 1;
	if (n > 3) return;
  float a[3] = {0, 0, 0};
	for (int i = 0; i < n; i++) {
		if (!parseMotionFloat(fields[i + 1], a[i])) return;
	}
	if ((!strcmp(cmd, "VEL") && n != 3) || (!strcmp(cmd, "POS") && n != 2)) return;
	if ((!strcmp(cmd, "ZERO") || !strcmp(cmd, "PING")) && n != 0) return;

  if (!strcmp(cmd, "VEL")) {                 // <VEL,vx,vy,w>   vx ignored (no strafing)
    moveRobot(0.0f, a[1], a[2]);
  } else if (!strcmp(cmd, "POS")) {          // <POS,x,y> relative to ZERO point
    portENTER_CRITICAL(&stateMux);
    cancelCatch(catchState);
    posTx = a[0]; posTy = a[1];
    posAlignHome = false;
    lastPosMs = millis();
    mode = MODE_POS;
    portEXIT_CRITICAL(&stateMux);
  } else if (!strcmp(cmd, "ZERO")) {
    portENTER_CRITICAL(&stateMux);
    odoX = 0; odoY = 0; odoTh = 0;
    mode = MODE_VEL;
    resetCatch(catchState);
    posTx = 0; posTy = 0; posAlignHome = false;
    tgtY = 0; tgtW = 0;
    lastCmdMs = millis();
    portEXIT_CRITICAL(&stateMux);
  } else if (!strcmp(cmd, "DUMP")) {          // <DUMP> -> <DUMP,STARTED|BUSY|MOVING|BLOCKED>, later <DUMP,DONE>
    const uint8_t r = binStartDump();
    char rb[40];
    snprintf(rb, sizeof(rb), "<DUMP,%s>\n", r == 0 ? "STARTED" : r == 1 ? "BUSY" : r == 2 ? "MOVING" : "BLOCKED");
    sendTo(rb);
    return;
  } else if (!strcmp(cmd, "FILL")) {          // <FILL> -> <FILL,fill_cm,rear_cm>  (-1 = no echo)
    char rb[48];
    snprintf(rb, sizeof(rb), "<FILL,%.1f,%.1f>\n", (float)fillCm, (float)rearCm);
    sendTo(rb);
    return;
  } else if (!strcmp(cmd, "AUTO")) {          // <AUTO,1> / <AUTO,0>
    autoDump = a[0] > 0.5f;
  } else if (!strcmp(cmd, "TILT")) {          // <TILT,deg> manual
    wakeServos();
    if (!binBusy) sv[0].tgt = constrain(a[0], SERVO_MIN_DEG, SERVO_MAX_DEG);
  } else if (!strcmp(cmd, "GATE")) {          // <GATE,1> open, <GATE,0> close
    wakeServos();
    if (!binBusy) {
      const bool o = a[0] > 0.5f;
      sv[1].tgt = o ? GATE_L_OPEN : GATE_L_CLOSED;
      sv[2].tgt = o ? GATE_R_OPEN : GATE_R_CLOSED;
    }
  } else if (!strcmp(cmd, "PING")) {
    sendTo("<CAPS,CATCH1>\n");
  } else {
    return;                                  // unknown command: ignore
  }
  char reply[40];
  snprintf(reply, sizeof(reply), "<ACK,%s>\n", cmd);
  sendTo(reply);
}

static void pollUdp() {
  int n = udp.parsePacket();
  while (n > 0) {
    char buf[96];
    const int len = udp.read(buf, sizeof(buf) - 1);
    if (len <= 0) break;
    buf[len] = 0;
    rIP = udp.remoteIP();
    rPort = udp.remotePort();
    if (strchr(buf, '<')) {
      char *p = buf;
      while ((p = strchr(p, '<')) != nullptr) {
        char *e = strchr(p, '>');
        if (!e) break;
        *e = 0;
        handleCmd(p + 1);
        p = e + 1;
      }
    } else {                                 // legacy "y,w" (normalised -1..1)
      float y, w;
      if (sscanf(buf, "%f,%f", &y, &w) == 2) applyDrive(y, w);
    }
    n = udp.parsePacket();
  }
}

// Motor control runs in its own task so a stuck WiFi client cannot stall it
static void controlTask(void *) {
  for (;;) {
    motionUpdate();
    binUpdate();
    vTaskDelay(1);
  }
}

static esp_err_t handleStatus(httpd_req_t *r) {
  char b[112];
  snprintf(b, sizeof(b), "%.2f,%.2f,%.2f,%.2f,%lu,%s",
           dbgTarget[LEFT],  measNorm[LEFT]  * MAX_WHEEL_MPS,
           dbgTarget[RIGHT], measNorm[RIGHT] * MAX_WHEEL_MPS,
           (unsigned long)(millis() / 1000), bootReason);
  return sendText(r, "text/plain", b);
}

static esp_err_t handleDrive(httpd_req_t *r) {
  float y = 0, w = 0;
  queryFloat(r, "y", y);
  queryFloat(r, "w", w);
  moveRobot(0.0f, constrain(y, -1.0f, 1.0f) * WIFI_MAX_Y, constrain(w, -1.0f, 1.0f) * WIFI_MAX_W);
  return sendText(r, "text/plain", "ok");
}

static void httpStart() {
  httpd_config_t cfg = HTTPD_DEFAULT_CONFIG();
  cfg.server_port       = 80;
  cfg.max_uri_handlers  = 12;
  cfg.max_open_sockets  = 5;       // lwIP has about 10 sockets in total; httpd needs 3, the UDP listener 1
  cfg.lru_purge_enable  = true;    // all sockets busy -> drop the oldest idle one
  cfg.recv_wait_timeout = 2;       // seconds
  cfg.send_wait_timeout = 2;
  cfg.stack_size        = 6144;
  cfg.task_priority     = 2;
  if (httpd_start(&httpd, &cfg) != ESP_OK) { Serial.println("HTTP server failed to start"); return; }

  static const struct { const char *uri; esp_err_t (*fn)(httpd_req_t *); } routes[] = {
    { "/",       handleRoot    },
    { "/drive",  handleDrive   },
    { "/status", handleStatus  },
    { "/bin",    handleBinPage },
    { "/servo",  handleServo   },
    { "/dump",   handleDump    },
    { "/dist",   handleDist    },
    { "/auto",   handleAuto    },
  };
  for (const auto &rt : routes) {
    httpd_uri_t u = {};
    u.uri      = rt.uri;
    u.method   = HTTP_GET;
    u.handler  = rt.fn;
    u.user_ctx = nullptr;
    httpd_register_uri_handler(httpd, &u);
  }
}

// ================================ ARDUINO ===================================

void setup() {
  Serial.begin(115200);
  robotBegin();
  binBegin();

  bool sta = false;
  if (STA_SSID[0]) {
    WiFi.mode(WIFI_STA);
    WiFi.begin(STA_SSID, STA_PASS);
    const uint32_t t0 = millis();
    while (WiFi.status() != WL_CONNECTED && millis() - t0 < 10000) delay(200);
    sta = (WiFi.status() == WL_CONNECTED);
  }
  if (!sta) {
    WiFi.mode(WIFI_AP);
    WiFi.softAP(AP_SSID, AP_PASS, AP_CHANNEL, 0, AP_MAX_CLIENTS);
  }
  WiFi.setSleep(false);                 // WiFi power-save adds random lag
  WiFi.setTxPower(WIFI_POWER_17dBm);    // strong room-range signal without peak 19.5 dBm brownout spikes

  httpStart();
  udp.begin(UDP_PORT);

  Serial.print(sta ? "Router mode, open http://" : "Own network 'Trashy', open http://");
  Serial.println(sta ? WiFi.localIP() : WiFi.softAPIP());
  {
    const esp_reset_reason_t rr = esp_reset_reason();
    bootReason = rr == ESP_RST_POWERON ? "power on" :
                 rr == ESP_RST_SW ? "software" :
                 rr == ESP_RST_PANIC ? "CRASH" :
                 rr == ESP_RST_BROWNOUT ? "BROWNOUT (power dip)" :
                 (rr == ESP_RST_INT_WDT || rr == ESP_RST_TASK_WDT || rr == ESP_RST_WDT) ? "watchdog" : "other";
    Serial.printf("Reset reason: %s (%d)\n", bootReason, (int)rr);
    Serial.printf("Bin: servos %d, sensors %d, auto-dump %d\n", USE_BIN_SERVOS, USE_BIN_SENSORS, (int)AUTO_DUMP_DEFAULT);
  }
  Serial.print("UDP port ");  Serial.println(UDP_PORT);

#if !PAIRING_TEST && !ENCODER_TEST
  xTaskCreatePinnedToCore(controlTask, "ctl", 8192, nullptr, 2, nullptr, 1);
#endif
}

void loop() {
#if PAIRING_TEST
  // Wheels OFF the ground. Drives one board at 40% for 1.5 s, prints encoder deltas, repeats.
  static uint8_t phase = 0;
  static uint32_t tStart = 0;
  static int32_t base[NUM_WHEELS] = {0};
  if (tStart == 0 || millis() - tStart > 1500) {
    if (tStart != 0) {
      Serial.printf("%s board driven -> FL %ld  FR %ld  RL %ld  RR %ld\n",
                    phase == 0 ? "LEFT(25/26)" : "RIGHT(32/33)",
                    (long)(encCount[FL] - base[FL]), (long)(encCount[FR] - base[FR]),
                    (long)(encCount[RL] - base[RL]), (long)(encCount[RR] - base[RR]));
      driveSide(LEFT, 0); driveSide(RIGHT, 0);
      phase ^= 1;
      delay(800);
    }
    for (uint8_t i = 0; i < NUM_WHEELS; i++) base[i] = encCount[i];
    tStart = millis();
    driveSide(phase == 0 ? LEFT : RIGHT, 0.4f);
  }
  return;
#endif
#if ENCODER_TEST
  static uint32_t t0 = 0;
  if (millis() - t0 >= 200) {
    t0 = millis();
    Serial.printf("FL %ld  FR %ld  RL %ld  RR %ld\n",
                  (long)encCount[FL], (long)encCount[FR],
                  (long)encCount[RL], (long)encCount[RR]);
  }
  return;
#endif

  // phone commands arrive in the httpd task (handleDrive -> moveRobot); nothing to poll here
  ultrasonicPoll();        // bin sensors (blocks at most 12 ms)
  autoDumpPoll();          // full bin -> dump by itself
  if (autoNoticeFlag) { autoNoticeFlag = false; sendTo("<DUMP,AUTO>\n"); }
  if (binDoneFlag) { binDoneFlag = false; sendTo("<DUMP,DONE>\n"); }
  pollUdp();               // computer / OpenCV commands
  {
    static uint32_t tOdo = 0;
    if (millis() - tOdo >= 50) {
      tOdo = millis();
      char b[96];
      portENTER_CRITICAL(&stateMux);
      const float x = odoX, y = odoY, vx = odoVx, vy = odoVy, heading = odoTh;
      portEXIT_CRITICAL(&stateMux);
      snprintf(b, sizeof(b), "<ODO,%.3f,%.3f,%.3f,%.3f,%.4f>\n", x, y, vx, vy, heading);
      sendTo(b);
    }
  }
  // motionUpdate() runs in controlTask; no command for CMD_TIMEOUT_MS -> ramps to stop

#if DEBUG_PRINT
  static uint32_t tp = 0;
  if (millis() - tp >= 200) {
    tp = millis();
    Serial.printf("L tgt %.2f meas %.2f | R tgt %.2f meas %.2f m/s\n",
                  dbgTarget[LEFT],  measNorm[LEFT]  * MAX_WHEEL_MPS,
                  dbgTarget[RIGHT], measNorm[RIGHT] * MAX_WHEEL_MPS);
  }
#endif
}
