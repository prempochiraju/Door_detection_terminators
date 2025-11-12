import asyncio
import numpy as np
from collections import deque
import time

from .pid import PID
from .calibration import prox_to_cm, cm_to_bin12
from .belief import belief_from_model
from .motion import turn_180_degrees
from .logging_utils import open_loggers, close_loggers
from .config import (
    DOOR_ENTER_THRESH, DOOR_EXIT_THRESH, MIN_DOOR_GAP_CM, FIRST_DOOR_DISABLE_CM, TARGET_DOOR,
    HZ, DT, SETPOINT_CM, FORWARD, MAX_W, MIN_W,
    WALL_SIDE_FORWARD, WALL_SIDE_RETURN,
    RIGHT_IR_IDX, LEFT_IR_IDX, HISTORY_LEN
)

async def run_autonomous(robot):
    # Controllers & histories for both legs
    controller_forward = PID(0.4, 0.02, 0.1, SETPOINT_CM)
    controller_return  = PID(0.4, 0.02, 0.1, SETPOINT_CM)

    ir_history_forward = deque([0]*HISTORY_LEN, maxlen=HISTORY_LEN)
    ir_history_return  = deque([0]*HISTORY_LEN, maxlen=HISTORY_LEN)

    # Door detection state
    door_count = 0
    in_door = False
    door_armed = True
    dist_since_last_door = 0.0

    reached_target = False
    returning = False

    dist_since_pred = 0.0
    total_forward_dist = 0.0
    return_travel = 0.0

    # Return leg
    return_door_count = 0
    return_in_door = False
    return_door_armed = True
    return_dist_since_last_door = 0.0

    # Logging
    pred_file, read_file, f_pred, f_read, pred_writer, read_writer = open_loggers()

    # Wait for valid pose
    pose = await robot.get_position()
    while pose is None:
        await asyncio.sleep(0.1)
        pose = await robot.get_position()
    last_pos = np.array((pose.x, pose.y))

    print("[auto] Starting autonomous run with door counting...")
    p_err = i_err = d_err = 0.0

    try:
        while True:
            pm = await robot.get_ir_proximity()
            pose = await robot.get_position()
            if pm is None or pm.sensors is None or pose is None:
                await asyncio.sleep(DT)
                continue

            # Choose side / controller
            if returning:
                current_wall_side = WALL_SIDE_RETURN
                ir_sensor_idx = LEFT_IR_IDX
                current_ir_history = ir_history_return
                current_controller = controller_return
            else:
                current_wall_side = WALL_SIDE_FORWARD
                ir_sensor_idx = RIGHT_IR_IDX
                current_ir_history = ir_history_forward
                current_controller = controller_forward

            prox_raw = pm.sensors[ir_sensor_idx]
            dist_cm = prox_to_cm(prox_raw)

            # PID
            u, p_err, i_err, d_err = current_controller.update(dist_cm, DT)
            if current_wall_side == "right":
                L = max(min(FORWARD - u, MAX_W), MIN_W)
                R = max(min(FORWARD + u, MAX_W), MIN_W)
            else:
                L = max(min(FORWARD + u, MAX_W), MIN_W)
                R = max(min(FORWARD - u, MAX_W), MIN_W)
            await robot.set_wheel_speeds(L, R)

            # Distance bookkeeping
            current_ir_history.append(cm_to_bin12(dist_cm))
            pos = np.array((pose.x, pose.y))
            step_dist = np.linalg.norm(pos - last_pos)
            dist_since_pred += step_dist

            if not returning:
                total_forward_dist += step_dist
                if not in_door:
                    dist_since_last_door += step_dist
            else:
                return_travel += step_dist
                if not return_in_door:
                    return_dist_since_last_door += step_dist

            last_pos = pos.copy()

            # BN update every ~10 cm
            if dist_since_pred >= 10.0:
                readings = {f"IR{i+1}": v for i, v in enumerate(current_ir_history)}
                pid_obs = (
                    int(round(abs(p_err) * 10)),
                    int(round(abs(i_err) * 10)),
                    int(round(abs(d_err) * 10)),
                )

                post, pdoor, pred = belief_from_model(readings, pid_obs)

                # Start-of-run suppression
                if not returning and total_forward_dist < FIRST_DOOR_DISABLE_CM:
                    pdoor_logic = 0.0
                else:
                    pdoor_logic = pdoor

                display_pred = pred
                if not returning and door_count == 0 and total_forward_dist < FIRST_DOOR_DISABLE_CM:
                    display_pred = "Wall_Start"

                # ---- Forward door logic ----
                if not returning and not reached_target:
                    if (not in_door) and door_armed \
                       and (pdoor_logic >= DOOR_ENTER_THRESH) \
                       and (total_forward_dist >= FIRST_DOOR_DISABLE_CM) \
                       and (dist_cm > SETPOINT_CM + 1.0):
                        in_door = True
                        door_armed = False
                        door_count += 1
                        print(f"Door {door_count} passed (forward).")

                        if door_count == TARGET_DOOR:
                            print(f"Reached target door {TARGET_DOOR}, stopping to accept cargo.")
                            reached_target = True
                            await robot.set_wheel_speeds(0, 0)
                            await asyncio.sleep(3.0)
                            print("Cargo accepted, turning 180 degrees and returning to start.")
                            await turn_180_degrees(robot)
                            returning = True
                            return_travel = 0.0
                            return_door_count = 0
                            return_in_door = False
                            return_door_armed = True
                            return_dist_since_last_door = 0.0

                    elif in_door and pdoor_logic <= DOOR_EXIT_THRESH:
                        in_door = False
                        dist_since_last_door = 0.0

                    if (not in_door) and (not door_armed) \
                       and dist_since_last_door >= MIN_DOOR_GAP_CM \
                       and pdoor_logic <= DOOR_EXIT_THRESH:
                        door_armed = True

                # ---- Return door logic (for logging) ----
                elif returning:
                    if (not return_in_door) and return_door_armed \
                       and (pdoor_logic >= DOOR_ENTER_THRESH) \
                       and (return_dist_since_last_door >= MIN_DOOR_GAP_CM) \
                       and (dist_cm > SETPOINT_CM + 1.0):
                        return_in_door = True
                        return_door_armed = False
                        return_door_count += 1
                        print(f"Return journey: Door {return_door_count} passed.")

                    elif return_in_door and pdoor_logic <= DOOR_EXIT_THRESH:
                        return_in_door = False
                        return_dist_since_last_door = 0.0

                    if (not return_in_door) and (not return_door_armed) \
                       and return_dist_since_last_door >= MIN_DOOR_GAP_CM \
                       and pdoor_logic <= DOOR_EXIT_THRESH:
                        return_door_armed = True

                # ---- Return stop condition ----
                if returning and (
                    return_door_count >= door_count
                    or return_travel >= 0.9 * total_forward_dist
                ):
                    print(
                        f"Returned to start vicinity "
                        f"(forward doors={door_count}, return doors={return_door_count}, "
                        f"forward_dist={total_forward_dist:.1f}, return_dist={return_travel:.1f}). Stopping."
                    )
                    await robot.set_wheel_speeds(0, 0)
                    pred_writer.writerow(
                        [time.time(), display_pred, pdoor,
                         door_count, return_door_count, "Stopped",
                         dist_since_last_door if not returning else return_dist_since_last_door,
                         current_wall_side, total_forward_dist, return_travel]
                    )
                    f_pred.flush()
                    break

                # ---- Console display & CSV logging ----
                current_gap = return_dist_since_last_door if returning else dist_since_last_door
                phase_tag = "RETURN" if returning else "FORWARD"
                wall_prefix = "RETURN WALL →" if returning else "WALL →"
                door_prefix = "RETURN DOOR →" if returning else "DOOR →"

                print(
                    f"[{phase_tag}] {wall_prefix} Pred={display_pred:<12} "
                    f"P(door)={pdoor:.3f} (logic={pdoor_logic:.3f}) | "
                    f"DoorCount={door_count} | ReturnDoorCount={return_door_count} | "
                    f"DistSinceDoor={current_gap:.1f} cm | "
                    f"ForwardDist={total_forward_dist:.1f} | ReturnDist={return_travel:.1f}"
                )

                if (not returning and in_door) or (returning and return_in_door):
                    print("=" * 60)
                    print(f"{door_prefix} Door {(door_count if not returning else return_door_count)} PASSED!".center(60))
                    print("=" * 60)

                pred_writer.writerow(
                    [time.time(), display_pred, pdoor,
                     door_count, return_door_count,
                     "Return" if returning else "Go",
                     current_gap, current_wall_side, total_forward_dist, return_travel]
                )
                f_pred.flush()

                ir_values = list(current_ir_history)
                read_writer.writerow(
                    [time.time()] + ir_values +
                    [round(p_err, 3), round(i_err, 3), round(d_err, 3),
                     display_pred, round(pdoor, 3),
                     door_count, return_door_count, returning, current_wall_side,
                     total_forward_dist, return_travel]
                )
                f_read.flush()

                dist_since_pred = 0.0

            await asyncio.sleep(DT)

    except KeyboardInterrupt:
        print("Interrupted by user.")
    finally:
        await robot.set_wheel_speeds(0, 0)
        close_loggers(robot, f_pred, f_read, pred_file, read_file)
