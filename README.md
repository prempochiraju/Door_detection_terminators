# Doorway-Detection-Robot

## Quick start
- Ensure `model/sensor_fusion_model.pkl` exists.
- (Optional) set `DOORWAY_ROOT` to override the project path.
- Install deps: `pip install irobot_edu_sdk numpy scipy`
- Run:
  - Windows:
    ```
    set PYTHONPATH=%CD%\src
    python src\ddr\main.py
    ```
  - Or as a module (if `src` is on sys.path):
    ```
    python -m ddr.main
    ```
