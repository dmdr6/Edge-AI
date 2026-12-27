#include <Arduino_LED_Matrix.h>
#include <Arduino_RouterBridge.h>

enum RobotState {
  STATE_IDLE = 0,
  STATE_WALK = 1,
  STATE_GRASP = 2,
  STATE_ALERT = 3
};

Arduino_LED_Matrix matrix;

RobotState currentState = STATE_IDLE;
uint8_t frameIndex = 0;
uint8_t activeFrame[8][13];
unsigned long lastFrameMs = 0;
const unsigned long FRAME_INTERVAL_MS = 350;

// 2 frames for IDLE (gentle eyes/dots)
const uint8_t IDLE_FRAMES[2][8][13] = {
  {
    {0,0,0,0,0,0,0,0,0,0,0,0,0},
    {0,0,0,1,1,0,0,0,1,1,0,0,0},
    {0,0,0,1,1,0,0,0,1,1,0,0,0},
    {0,0,0,0,0,0,0,0,0,0,0,0,0},
    {0,0,0,0,0,1,1,1,0,0,0,0,0},
    {0,0,0,0,0,0,0,0,0,0,0,0,0},
    {0,0,0,0,0,0,0,0,0,0,0,0,0},
    {0,0,0,0,0,0,0,0,0,0,0,0,0}
  },
  {
    {0,0,0,0,0,0,0,0,0,0,0,0,0},
    {0,0,0,0,0,0,0,0,0,0,0,0,0},
    {0,0,0,1,1,0,0,0,1,1,0,0,0},
    {0,0,0,0,0,0,0,0,0,0,0,0,0},
    {0,0,0,0,0,1,1,1,0,0,0,0,0},
    {0,0,0,0,0,0,0,0,0,0,0,0,0},
    {0,0,0,0,0,0,0,0,0,0,0,0,0},
    {0,0,0,0,0,0,0,0,0,0,0,0,0}
  }
};

// 2 frames for WALK (stepping vertical bars shifting right)
const uint8_t WALK_FRAMES[2][8][13] = {
  {
    {0,1,1,0,0,0,1,1,0,0,0,1,1},
    {0,1,1,0,0,0,1,1,0,0,0,1,1},
    {0,1,1,0,0,0,1,1,0,0,0,1,1},
    {0,1,1,0,0,0,1,1,0,0,0,1,1},
    {0,0,0,1,1,0,0,0,1,1,0,0,0},
    {0,0,0,1,1,0,0,0,1,1,0,0,0},
    {0,0,0,1,1,0,0,0,1,1,0,0,0},
    {0,0,0,1,1,0,0,0,1,1,0,0,0}
  },
  {
    {0,0,0,1,1,0,0,0,1,1,0,0,0},
    {0,0,0,1,1,0,0,0,1,1,0,0,0},
    {0,0,0,1,1,0,0,0,1,1,0,0,0},
    {0,0,0,1,1,0,0,0,1,1,0,0,0},
    {0,1,1,0,0,0,1,1,0,0,0,1,1},
    {0,1,1,0,0,0,1,1,0,0,0,1,1},
    {0,1,1,0,0,0,1,1,0,0,0,1,1},
    {0,1,1,0,0,0,1,1,0,0,0,1,1}
  }
};

// 2 frames for GRASP (open brackets closing into a firm grip)
const uint8_t GRASP_FRAMES[2][8][13] = {
  {
    {0,1,1,0,0,0,0,0,0,0,1,1,0},
    {0,1,0,0,0,0,0,0,0,0,0,1,0},
    {0,1,0,0,0,0,0,0,0,0,0,1,0},
    {0,1,0,0,0,0,0,0,0,0,0,1,0},
    {0,1,0,0,0,0,0,0,0,0,0,1,0},
    {0,1,0,0,0,0,0,0,0,0,0,1,0},
    {0,1,1,0,0,0,0,0,0,0,1,1,0},
    {0,0,0,0,0,0,0,0,0,0,0,0,0}
  },
  {
    {0,0,0,0,1,1,0,1,1,0,0,0,0},
    {0,0,0,0,1,0,0,0,1,0,0,0,0},
    {0,0,0,0,1,0,0,0,1,0,0,0,0},
    {0,0,0,0,1,0,0,0,1,0,0,0,0},
    {0,0,0,0,1,0,0,0,1,0,0,0,0},
    {0,0,0,0,1,0,0,0,1,0,0,0,0},
    {0,0,0,0,1,1,0,1,1,0,0,0,0},
    {0,0,0,0,0,0,0,0,0,0,0,0,0}
  }
};

// 2 frames for ALERT (expanded vs compact warning pulse/diamond)
const uint8_t ALERT_FRAMES[2][8][13] = {
  {
    {0,0,0,0,0,0,1,0,0,0,0,0,0},
    {0,0,0,0,0,1,1,1,0,0,0,0,0},
    {0,0,0,0,1,0,1,0,1,0,0,0,0},
    {0,0,0,1,0,0,1,0,0,1,0,0,0},
    {0,0,0,0,1,0,1,0,1,0,0,0,0},
    {0,0,0,0,0,1,1,1,0,0,0,0,0},
    {0,0,0,0,0,0,1,0,0,0,0,0,0},
    {0,0,0,0,0,0,0,0,0,0,0,0,0}
  },
  {
    {0,0,0,0,0,0,0,0,0,0,0,0,0},
    {0,0,0,0,0,0,1,0,0,0,0,0,0},
    {0,0,0,0,0,1,1,1,0,0,0,0,0},
    {0,0,0,0,1,0,1,0,1,0,0,0,0},
    {0,0,0,0,0,1,1,1,0,0,0,0,0},
    {0,0,0,0,0,0,1,0,0,0,0,0,0},
    {0,0,0,0,0,0,0,0,0,0,0,0,0},
    {0,0,0,0,0,0,0,0,0,0,0,0,0}
  }
};

// Active-low helper: true = LED ON (LOW), false = LED OFF (HIGH)
void setChannel(int pin, bool active) {
  digitalWrite(pin, active ? LOW : HIGH);
}

void setMcuRgbForState(RobotState state, uint8_t phase) {
#if defined(LED3_R) && defined(LED3_G) && defined(LED3_B)
  if (state == STATE_IDLE) {
    setChannel(LED3_R, false);
    setChannel(LED3_G, false);
    setChannel(LED3_B, true);   // Blue
  } else if (state == STATE_WALK) {
    setChannel(LED3_R, false);
    setChannel(LED3_G, true);   // Green
    setChannel(LED3_B, false);
  } else if (state == STATE_GRASP) {
    setChannel(LED3_R, true);   // Amber/Yellow (Red + Green)
    setChannel(LED3_G, true);
    setChannel(LED3_B, false);
  } else if (state == STATE_ALERT) {
    bool pulse = (phase % 2 == 0);
    setChannel(LED3_R, pulse);  // Pulsing Red
    setChannel(LED3_G, false);
    setChannel(LED3_B, false);
  }
#endif

#if defined(LED4_R) && defined(LED4_G) && defined(LED4_B)
  bool beat = (phase % 2 == 0);
  setChannel(LED4_R, false);
  setChannel(LED4_G, false);
  setChannel(LED4_B, beat);
#endif
}

const char* stateToName(RobotState state) {
  switch (state) {
    case STATE_WALK:  return "WALK";
    case STATE_GRASP: return "GRASP";
    case STATE_ALERT: return "ALERT";
    case STATE_IDLE:
    default:          return "IDLE";
  }
}

RobotState parseStateName(String raw) {
  raw.trim();
  raw.toUpperCase();
  if (raw == "WALK")  return STATE_WALK;
  if (raw == "GRASP") return STATE_GRASP;
  if (raw == "ALERT") return STATE_ALERT;
  return STATE_IDLE;
}

void renderCurrentFrame() {
  const uint8_t (*framePtr)[13] = nullptr;
  uint8_t idx = frameIndex % 2;

  if (currentState == STATE_IDLE) {
    framePtr = IDLE_FRAMES[idx];
  } else if (currentState == STATE_WALK) {
    framePtr = WALK_FRAMES[idx];
  } else if (currentState == STATE_GRASP) {
    framePtr = GRASP_FRAMES[idx];
  } else {
    framePtr = ALERT_FRAMES[idx];
  }

  for (int r = 0; r < 8; r++) {
    for (int c = 0; c < 13; c++) {
      activeFrame[r][c] = framePtr[r][c];
    }
  }

  matrix.renderBitmap(activeFrame, 8, 13);
  setMcuRgbForState(currentState, frameIndex);
}

String set_state(String nextStateStr) {
  RobotState parsed = parseStateName(nextStateStr);
  currentState = parsed;
  frameIndex = 0;
  lastFrameMs = millis();
  renderCurrentFrame();

  Monitor.print("[MCU] State updated via Bridge -> ");
  Monitor.println(stateToName(currentState));

  return String("SET:") + stateToName(currentState);
}

void setupMcuRgbPins() {
#if defined(LED3_R) && defined(LED3_G) && defined(LED3_B)
  pinMode(LED3_R, OUTPUT);
  pinMode(LED3_G, OUTPUT);
  pinMode(LED3_B, OUTPUT);
  setChannel(LED3_R, false);
  setChannel(LED3_G, false);
  setChannel(LED3_B, false);
#endif

#if defined(LED4_R) && defined(LED4_G) && defined(LED4_B)
  pinMode(LED4_R, OUTPUT);
  pinMode(LED4_G, OUTPUT);
  pinMode(LED4_B, OUTPUT);
  setChannel(LED4_R, false);
  setChannel(LED4_G, false);
  setChannel(LED4_B, false);
#endif
}

void setup() {
  Monitor.begin();
  setupMcuRgbPins();
  matrix.begin();
  matrix.clear();
  Bridge.begin();
  Bridge.provide_safe("set_state", set_state);
  renderCurrentFrame();
  Monitor.println("[MCU] Ready for live Bridge state commands.");
}

void loop() {
  unsigned long now = millis();
  if (now - lastFrameMs >= FRAME_INTERVAL_MS) {
    lastFrameMs = now;
    frameIndex++;
    renderCurrentFrame();
  }
}
