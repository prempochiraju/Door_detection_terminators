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
        print("\nKeyboard interrupt.")

if __name__ == "__main__":
    run()
