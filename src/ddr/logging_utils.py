import csv
import time
from .config import DATA_DIR

def open_loggers():
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    pred_file = DATA_DIR / f"predictions_{timestamp}.csv"
    read_file = DATA_DIR / f"readings_{timestamp}.csv"

    f_pred = open(pred_file, "w", newline="", encoding="utf-8")
    f_read = open(read_file, "w", newline="", encoding="utf-8")

    pred_writer = csv.writer(f_pred)
    read_writer = csv.writer(f_read)

    pred_writer.writerow(
        ["Timestamp", "Pred_Location", "P_Door", "DoorCount", "ReturnDoorCount",
         "State", "DistSinceLastDoor", "Wall_Side", "TotalForwardDist", "ReturnTravel"]
    )
    read_writer.writerow(
        ["Timestamp"] +
        [f"IR{i+1}" for i in range(9)] +
        ["PID_P", "PID_I", "PID_D",
         "Pred_Location", "P_Door",
         "DoorCount", "ReturnDoorCount", "Returning", "Wall_Side",
         "TotalForwardDist", "ReturnTravel"]
    )

    return (pred_file, read_file, f_pred, f_read, pred_writer, read_writer)

def close_loggers(robot, f_pred, f_read, pred_file, read_file):
    try:
        f_pred.close()
        f_read.close()
    finally:
        print(f"[auto] Saved predictions → {pred_file.resolve()}")
        print(f"[auto] Saved readings    → {read_file.resolve()}")
