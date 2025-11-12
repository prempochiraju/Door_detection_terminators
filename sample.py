import os
from pathlib import Path
from textwrap import dedent

# -------- choose project root --------
DEFAULT_ROOT = Path(r"C:\Users\pyppr\projects\Door_detection_terminators")
PROJECT_ROOT = Path(os.environ.get("DOORWAY_ROOT", "")).expanduser().resolve() if os.environ.get("DOORWAY_ROOT") else DEFAULT_ROOT

# -------- folders to create --------
folders = [
    PROJECT_ROOT / "src" / "ddr",
    PROJECT_ROOT / "model",
    PROJECT_ROOT / "data",
    PROJECT_ROOT / "cpts",
]

# -------- files to create (path -> content) --------
files = {
    PROJECT_ROOT / "src" / "ddr" / "__init__.py": "",
    PROJECT_ROOT / "src" / "ddr" / "config.py": dedent("""\
        # Configuration and path resolution for Doorway-Detection-Robot
        import os
        from pathlib import Path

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
            PROJECT_ROOT = Path(r"C:\\Users\\pyppr\\projects\\Doorway-Detection-Robot").resolve()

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

        DOOR_STATES = ["Door_Start", "Door", "Door_Passed"]
        DOOR_ENTER_THRESH = 0.7
        DOOR_EXIT_THRESH  = 0.4
        MIN_DOOR_GAP_CM   = 40.0
        FIRST_DOOR_DISABLE_CM = 40.0
        TARGET_DOOR = 3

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
    """),
    PROJECT_ROOT / "src" / "ddr" / "pid.py": dedent("""\
        class PID:
            def __init__(self, kp, ki, kd, setpoint=0.0):
                self.kp, self.ki, self.kd, self.setpoint = kp, ki, kd, setpoint
                self._integ = 0.0
                self._prev = None

            def update(self, measurement, dt):
                error = self.setpoint - measurement
                self._integ += error * dt
                if self._prev is None or dt <= 0:
                    deriv = 0.0
                else:
                    deriv = (error - self._prev) / dt
                self._prev = error
                return self.kp * error + self.ki * self._integ + self.kd * deriv, error, self._integ, deriv
    """),
    PROJECT_ROOT / "src" / "ddr" / "calibration.py": dedent("""\
        import numpy as np
        from scipy.optimize import curve_fit

        _readings = np.array([2525,1560,1060,660,520,350,270,200,150,120,90,70,50,40,30,24,15])
        _distances = np.array([1,1.5,2,2.5,3,3.5,4,4.5,5,5.5,6,6.5,7,7.5,8,8.5,9])

        def _model_function(r, A, B):
            return A + B * np.log(r)

        _params, _ = curve_fit(_model_function, _readings, _distances)
        A_CALIB, B_CALIB = float(_params[0]), float(_params[1])

        def prox_to_cm(sensor_reading: float) -> float:
            try:
                if sensor_reading and sensor_reading > 0:
                    d = A_CALIB + B_CALIB * np.log(sensor_reading)
                    if np.isinf(d) or np.isnan(d):
                        return 50.0
                    return min(round(float(d), 2), 50.0)
            except Exception:
                return 50.0
            return 50.0

        def cm_to_bin12(cm: float) -> int:
            return int(max(0, min(11, int(round(cm)))))
    """),
    PROJECT_ROOT / "src" / "ddr" / "belief.py": dedent("""\
        import pickle
        from .config import MODEL_PATH, DOOR_STATES

        print("[load] Loading Bayesian Network model...")
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model file not found:\\n  {MODEL_PATH}\\n"
                f"Expected at: {MODEL_PATH.parent} (make sure sensor_fusion_model.pkl is there)"
            )

        with open(MODEL_PATH, "rb") as mf:
            _model = pickle.load(mf)

        try:
            PRIOR = _model["prior"]
            CPTS  = _model["cpts"]
        except Exception as e:
            raise KeyError("Model file missing keys 'prior' and 'cpts'.") from e

        def _normalize(d):
            s = sum(d.values()) or 1.0
            return {k: v / s for k, v in d.items()}

        def belief_from_model(readings, pid_obs, prior=PRIOR, cpts=CPTS):
            post = dict(prior)
            for feat, v in readings.items():
                locs, _, table = cpts.get(feat, ([], [], {}))
                for loc in post:
                    post[loc] *= table.get(loc, {}).get(v, 1e-9)
            for pid_feat, pid_val in zip(["P","I","D"], pid_obs):
                locs, _, table = cpts.get(pid_feat, ([], [], {}))
                for loc in post:
                    post[loc] *= table.get(loc, {}).get(pid_val, 1e-9)
            post = _normalize(post)
            pdoor = sum(post.get(s, 0) for s in DOOR_STATES)
            pred  = max(post, key=post.get)
            return post, pdoor, pred
    """),
    PROJECT_ROOT / "src" / "ddr" / "motion.py": dedent("""\
        import asyncio

        async def turn_180_degrees(robot):
            print("Turning 180 degrees...")
            await robot.set_wheel_speeds(-10, 10)
            await asyncio.sleep(2.8)  # tune this
            await robot.set_wheel_speeds(0, 0)
            print("180-degree turn completed")
    """),
    PROJECT_ROOT / "src" / "ddr" / "logging_utils.py": dedent("""\
        import csv, time
        from .config import DATA_DIR

        def open_loggers():
            timestamp = time.strftime('%Y%m%d_%H%M%S')
            pred_file = DATA_DIR / f"predictions_{timestamp}.csv"
            read_file = DATA_DIR / f"readings_{timestamp}.csv"
            f_pred = open(pred_file, "w", newline="", encoding="utf-8")
            f_read = open(read_file, "w", newline="", encoding="utf-8")
            pred_writer = csv.writer(f_pred); read_writer = csv.writer(f_read)

            pred_writer.writerow(["Timestamp","Pred_Location","P_Door","DoorCount","ReturnDoorCount",
                                  "State","DistSinceLastDoor","Wall_Side","TotalForwardDist","ReturnTravel"])
            read_writer.writerow(["Timestamp"]+[f"IR{i+1}" for i in range(9)]+
                                 ["PID_P","PID_I","PID_D","Pred_Location","P_Door","DoorCount",
                                  "ReturnDoorCount","Returning","Wall_Side","TotalForwardDist","ReturnTravel"])
            return (pred_file, read_file, f_pred, f_read, pred_writer, read_writer)

        def close_loggers(robot, f_pred, f_read, pred_file, read_file):
            try:
                f_pred.close(); f_read.close()
            finally:
                print(f"[auto] Saved predictions → {pred_file.resolve()}")
                print(f"[auto] Saved readings    → {read_file.resolve()}")
    """),
    PROJECT_ROOT / "src" / "ddr" / "autonomous.py": dedent("""\
        import asyncio, time
        import numpy as np
        from collections import deque
        from .pid import PID
        from .calibration import prox_to_cm, cm_to_bin12
        from .belief import belief_from_model
        from .motion import turn_180_degrees
        from .logging_utils import open_loggers, close_loggers
        from .config import (
            DOOR_ENTER_THRESH, DOOR_EXIT_THRESH, MIN_DOOR_GAP_CM, FIRST_DOOR_DISABLE_CM, TARGET_DOOR,
            DT, SETPOINT_CM, FORWARD, MAX_W, MIN_W,
            WALL_SIDE_FORWARD, WALL_SIDE_RETURN, RIGHT_IR_IDX, LEFT_IR_IDX, HISTORY_LEN
        )

        async def run_autonomous(robot):
            controller_forward = PID(0.4, 0.02, 0.1, SETPOINT_CM)
            controller_return  = PID(0.4, 0.02, 0.1, SETPOINT_CM)

            ir_history_forward = deque([0]*HISTORY_LEN, maxlen=HISTORY_LEN)
            ir_history_return  = deque([0]*HISTORY_LEN, maxlen=HISTORY_LEN)

            door_count = 0; in_door = False; door_armed = True; dist_since_last_door = 0.0
            reached_target = False; returning = False
            dist_since_pred = 0.0; total_forward_dist = 0.0; return_travel = 0.0

            return_door_count = 0; return_in_door = False; return_door_armed = True; return_dist_since_last_door = 0.0

            pred_file, read_file, f_pred, f_read, pred_writer, read_writer = open_loggers()

            pose = await robot.get_position()
            while pose is None:
                await asyncio.sleep(0.1)
                pose = await robot.get_position()
            last_pos = np.array((pose.x, pose.y))

            print("[auto] Starting autonomous run with door counting...")
            p_err = i_err = d_err = 0.0

            try:
                while True:
                    pm = await robot.get_ir_proximity(); pose = await robot.get_position()
                    if pm is None or pm.sensors is None or pose is None:
                        await asyncio.sleep(DT); continue

                    if returning:
                        current_wall_side = WALL_SIDE_RETURN; ir_sensor_idx = LEFT_IR_IDX
                        current_ir_history = ir_history_return; current_controller = controller_return
                    else:
                        current_wall_side = WALL_SIDE_FORWARD; ir_sensor_idx = RIGHT_IR_IDX
                        current_ir_history = ir_history_forward; current_controller = controller_forward

                    prox_raw = pm.sensors[ir_sensor_idx]
                    dist_cm = prox_to_cm(prox_raw)

                    u, p_err, i_err, d_err = current_controller.update(dist_cm, DT)
                    if current_wall_side == "right":
                        L = max(min(FORWARD - u, MAX_W), MIN_W); R = max(min(FORWARD + u, MAX_W), MIN_W)
                    else:
                        L = max(min(FORWARD + u, MAX_W), MIN_W); R = max(min(FORWARD - u, MAX_W), MIN_W)
                    await robot.set_wheel_speeds(L, R)

                    current_ir_history.append(cm_to_bin12(dist_cm))
                    pos = np.array((pose.x, pose.y))
                    step_dist = np.linalg.norm(pos - last_pos)
                    dist_since_pred += step_dist

                    if not returning:
                        total_forward_dist += step_dist
                        if not in_door: dist_since_last_door += step_dist
                    else:
                        return_travel += step_dist
                        if not return_in_door: return_dist_since_last_door += step_dist

                    last_pos = pos.copy()

                    if dist_since_pred >= 10.0:
                        readings = {f"IR{i+1}": v for i, v in enumerate(current_ir_history)}
                        pid_obs = (int(round(abs(p_err)*10)), int(round(abs(i_err)*10)), int(round(abs(d_err)*10)))
                        post, pdoor, pred = belief_from_model(readings, pid_obs)

                        pdoor_logic = 0.0 if (not returning and total_forward_dist < FIRST_DOOR_DISABLE_CM) else pdoor
                        display_pred = "Wall_Start" if (not returning and door_count == 0 and total_forward_dist < FIRST_DOOR_DISABLE_CM) else pred

                        if not returning and not reached_target:
                            if (not in_door) and door_armed and (pdoor_logic >= DOOR_ENTER_THRESH) and \
                               (total_forward_dist >= FIRST_DOOR_DISABLE_CM) and (dist_cm > SETPOINT_CM + 1.0):
                                in_door = True; door_armed = False; door_count += 1
                                print(f"Door {door_count} passed (forward).")
                                if door_count == TARGET_DOOR:
                                    print(f"Reached target door {TARGET_DOOR}, stopping to accept cargo.")
                                    reached_target = True
                                    await robot.set_wheel_speeds(0, 0); await asyncio.sleep(3.0)
                                    print("Cargo accepted, turning 180 degrees and returning to start.")
                                    await turn_180_degrees(robot)
                                    returning = True
                                    return_travel = 0.0; return_door_count = 0; return_in_door = False
                                    return_door_armed = True; return_dist_since_last_door = 0.0

                            elif in_door and pdoor_logic <= DOOR_EXIT_THRESH:
                                in_door = False; dist_since_last_door = 0.0

                            if (not in_door) and (not door_armed) and (dist_since_last_door >= MIN_DOOR_GAP_CM) and (pdoor_logic <= DOOR_EXIT_THRESH):
                                door_armed = True

                        elif returning:
                            if (not return_in_door) and return_door_armed and (pdoor_logic >= DOOR_ENTER_THRESH) and \
                               (return_dist_since_last_door >= MIN_DOOR_GAP_CM) and (dist_cm > SETPOINT_CM + 1.0):
                                return_in_door = True; return_door_armed = False; return_door_count += 1
                                print(f"Return journey: Door {return_door_count} passed.")
                            elif return_in_door and pdoor_logic <= DOOR_EXIT_THRESH:
                                return_in_door = False; return_dist_since_last_door = 0.0
                            if (not return_in_door) and (not return_door_armed) and (return_dist_since_last_door >= MIN_DOOR_GAP_CM) and (pdoor_logic <= DOOR_EXIT_THRESH):
                                return_door_armed = True

                        if returning and (return_door_count >= door_count or return_travel >= 0.9 * total_forward_dist):
                            print(f"Returned to start vicinity (forward doors={door_count}, return doors={return_door_count}, "
                                  f"forward_dist={total_forward_dist:.1f}, return_dist={return_travel:.1f}). Stopping.")
                            await robot.set_wheel_speeds(0, 0)
                            pred_writer.writerow([time.time(), display_pred, pdoor, door_count, return_door_count, "Stopped",
                                                  dist_since_last_door if not returning else return_dist_since_last_door,
                                                  current_wall_side, total_forward_dist, return_travel])
                            f_pred.flush()
                            break

                        current_gap = return_dist_since_last_door if returning else dist_since_last_door
                        phase_tag = "RETURN" if returning else "FORWARD"
                        wall_prefix = "RETURN WALL →" if returning else "WALL →"
                        door_prefix = "RETURN DOOR →" if returning else "DOOR →"

                        print(f"[{phase_tag}] {wall_prefix} Pred={display_pred:<12} P(door)={pdoor:.3f} (logic={pdoor_logic:.3f}) | "
                              f"DoorCount={door_count} | ReturnDoorCount={return_door_count} | "
                              f"DistSinceDoor={current_gap:.1f} cm | ForwardDist={total_forward_dist:.1f} | ReturnDist={return_travel:.1f}")

                        if (not returning and in_door) or (returning and return_in_door):
                            print("=" * 60); print(f"{door_prefix} Door {(door_count if not returning else return_door_count)} PASSED!".center(60)); print("=" * 60)

                        pred_writer.writerow([time.time(), display_pred, pdoor, door_count, return_door_count,
                                              "Return" if returning else "Go", current_gap, current_wall_side,
                                              total_forward_dist, return_travel]); f_pred.flush()

                        ir_values = list(current_ir_history)
                        read_writer.writerow([time.time()] + ir_values + [round(p_err,3), round(i_err,3), round(d_err,3),
                                              display_pred, round(pdoor,3), door_count, return_door_count, returning,
                                              current_wall_side, total_forward_dist, return_travel]); f_read.flush()

                        dist_since_pred = 0.0

                    await asyncio.sleep(DT)

            except KeyboardInterrupt:
                print("Interrupted by user.")
            finally:
                await robot.set_wheel_speeds(0, 0)
                close_loggers(robot, f_pred, f_read, pred_file, read_file)
    """),
    PROJECT_ROOT / "src" / "ddr" / "main.py": dedent("""\
        from irobot_edu_sdk.backend.bluetooth import Bluetooth
        from irobot_edu_sdk.robots import Create3, event
        from .config import ROBOT_NAME
        from .autonomous import run_autonomous

        bt = Bluetooth(ROBOT_NAME)
        robot = Create3(bt)

        @event(robot.when_play)
        async def play(_):
            print(f"[main] Connected to {ROBOT_NAME}. Beginning autonomous run...")
            await run_autonomous(robot)

        def run():
            try:
                robot.play()
            except KeyboardInterrupt:
                print("\\nKeyboard interrupt.")

        if __name__ == "__main__":
            run()
    """),
    PROJECT_ROOT / "README.md": dedent("""\
        # Doorway-Detection-Robot

        ## Quick start
        - Ensure `model/sensor_fusion_model.pkl` exists.
        - (Optional) set `DOORWAY_ROOT` to override the project path.
        - Install deps: `pip install irobot_edu_sdk numpy scipy`
        - Run:
          - Windows:
            ```
            set PYTHONPATH=%CD%\\src
            python src\\ddr\\main.py
            ```
          - Or as a module (if `src` is on sys.path):
            ```
            python -m ddr.main
            ```
    """),
}

def main():
    print(f"[setup] Project root: {PROJECT_ROOT}")
    for d in folders:
        d.mkdir(parents=True, exist_ok=True)
        print(f"[mkdir] {d}")

    for path, content in files.items():
        if not path.parent.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_text(content, encoding="utf-8")
            print(f"[write] {path}")
        else:
            print(f"[skip ] {path} (exists)")

    print("\nDone. Next:")
    print("  1) Put your BN pickle at: model/sensor_fusion_model.pkl")
    print("  2) Install deps: pip install irobot_edu_sdk numpy scipy")
    print("  3) Run: set PYTHONPATH=%CD%\\src && python src\\ddr\\main.py")

if __name__ == "__main__":
    main()
