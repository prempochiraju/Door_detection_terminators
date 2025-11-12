import os
from pathlib import Path

# -------- Project root resolution --------
_THIS_FILE = Path(__file__).resolve()
_PROJECT_CANDIDATE = None
for p in [_THIS_FILE.parent, *_THIS_FILE.parents]:
    if p.name == "Doorway-Detection-Robot":
        _PROJECT_CANDIDATE = p
        break

_ENV_ROOT = os.environ.get("DOORWAY_ROOT", "").strip()

if _ENV_ROOT:
    PROJECT_ROOT = Path(_ENV_ROOT).expanduser().resolve()
elif _PROJECT_CANDIDATE is not None:
    PROJECT_ROOT = _PROJECT_CANDIDATE
else:
    PROJECT_ROOT = Path(r"C:\Users\pyppr\projects\Doorway-Detection-Robot").resolve()

DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "model"
MODEL_PATH = MODEL_DIR / "sensor_fusion_model.pkl"
CPTS_DIR = PROJECT_ROOT / "cpts"

DATA_DIR.mkdir(parents=True, exist_ok=True)

print("[paths]")
print("  PROJECT_ROOT :", PROJECT_ROOT)
print("  DATA_DIR     :", DATA_DIR)
print("  MODEL_PATH   :", MODEL_PATH)
print("  CPTS_DIR     :", CPTS_DIR)

# ---- Door / belief thresholds ----
DOOR_STATES = ["Door_Start", "Door", "Door_Passed"]
DOOR_ENTER_THRESH = 0.7
DOOR_EXIT_THRESH  = 0.4
MIN_DOOR_GAP_CM   = 40.0
FIRST_DOOR_DISABLE_CM = 40.0
TARGET_DOOR = 3

# ---- Robot / control ----
ROBOT_NAME = "iRobot_25"
HZ = 10.0
DT = 1.0 / HZ
SETPOINT_CM = 6.0
FORWARD = 12.0
MAX_W, MIN_W = 21.0, 1.0

WALL_SIDE_FORWARD = "right"
WALL_SIDE_RETURN  = "left"
RIGHT_IR_IDX, LEFT_IR_IDX = 6, 0
HISTORY_LEN = 9
