import asyncio

async def turn_180_degrees(robot):
    """Perform a 180-degree turn in place; adjust timings for your robot."""
    print("Turning 180 degrees...")
    await robot.set_wheel_speeds(-10, 10)   # clockwise
    await asyncio.sleep(2.8)                # tune this for your Create3
    await robot.set_wheel_speeds(0, 0)
    print("180-degree turn completed")
