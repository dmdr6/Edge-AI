import sys
import time
from arduino.app_utils import App, Bridge, Leds

STATE_RGB = {
    "IDLE": (0, 0, 1),   # Blue
    "WALK": (0, 1, 0),   # Green
    "GRASP": (1, 1, 0),  # Yellow (Red + Green)
    "ALERT": (1, 0, 0),  # Red
}

SAMPLE_PROMPTS = [
    "stand by and wait",
    "walk forward across the room",
    "grasp the object on the table",
    "warning obstacle detected stop",
    "unknown command check fallback",
]

current_state = "IDLE"
step_index = 0


def decide_state(prompt: str) -> str:
  cleaned = (prompt or "").strip().lower()
  if not cleaned:
    return "IDLE"

  if any(word in cleaned for word in ("alert", "warn", "danger", "stop", "hazard", "obstacle")):
    return "ALERT"
  if any(word in cleaned for word in ("grasp", "grab", "pick", "hold", "grip", "catch")):
    return "GRASP"
  if any(word in cleaned for word in ("walk", "move", "step", "go", "patrol", "forward")):
    return "WALK"
  if any(word in cleaned for word in ("idle", "wait", "stand", "rest", "pause")):
    return "IDLE"

  return "IDLE"


def set_planning_leds(target_state: str):
  r, g, b = STATE_RGB.get(target_state, (0, 0, 1))
  Leds.set_led1_color(r, g, b)
  Leds.set_led2_color(1, 0, 1)


def set_active_leds(active_state: str):
  r, g, b = STATE_RGB.get(active_state, (0, 0, 1))
  Leds.set_led1_color(r, g, b)
  Leds.set_led2_color(0, 1, 0)


def clear_leds():
  Leds.set_led1_color(0, 0, 0)
  Leds.set_led2_color(0, 0, 0)


def get_next_prompt() -> str:
  global step_index
  if sys.stdin and not sys.stdin.isatty():
    line = sys.stdin.readline()
    if line:
      return line.strip()

  prompt = SAMPLE_PROMPTS[step_index % len(SAMPLE_PROMPTS)]
  step_index += 1
  return prompt


def push_state_to_mcu(state_name: str):
  try:
    ack = Bridge.call("set_state", state_name)
    print(f"[MPU] Bridge ack: {ack}")
  except Exception as exc:
    print(f"[MPU] Bridge sync failed for {state_name}: {exc}")


def loop():
  global current_state

  prompt = get_next_prompt()
  print(f"[MPU] Prompt: '{prompt}' -> PLANNING...")
  candidate_state = decide_state(prompt)
  set_planning_leds(candidate_state)
  time.sleep(0.6)

  prev_state = current_state
  current_state = candidate_state
  set_active_leds(current_state)
  push_state_to_mcu(current_state)
  print(f"[MPU] ACTIVE state: {current_state} (was {prev_state})")

  time.sleep(2.4)


try:
  App.run(user_loop=loop)
finally:
  clear_leds()
