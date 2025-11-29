import asyncio

from mavsdk import System
from mavsdk.action import ActionError
from mavsdk.action import OrbitYaw, OrbitExecutionMode

# ========================
# CONFIG (CORE PARAMETERS)
# ========================

ALT_M = 30.0  # Flight altitude (relative, m)
ORBIT_RADIUS_M = 25.0  # Orbit radius (m)
ORBIT_SPEED_MPS = 4.0  # Tangential speed (m/s)
TOTAL_TIME = 180.0  # How long to orbit (s)


# ========================
# MAIN ORBIT CONTROLimport asyncio
import math

from mavsdk import System
from mavsdk.action import ActionError
from mavsdk.action import OrbitYaw, OrbitExecutionMode  # New imports for do_orbit

# ========================
# CONFIG (SIMPLIFIED CORE PARAMETERS)
# ========================

ALT_M = 30.0  # Target flight altitude (relative, m)
ORBIT_RADIUS_M = 25.0  # Target orbit radius (m)
ORBIT_SPEED_MPS = 4.0  # Tangential speed (m/s)
TOTAL_TIME = 180.0  # How long to orbit (s)


# ========================
# MAIN ORBIT CONTROL
# ========================

async def main():
    drone = System()
    await drone.connect(system_address="udp://:14540")
    print("Connecting...")
    async for state in drone.core.connection_state():
        if state.is_connected:
            print("✅ Connected")
            break

    print("Waiting for GPS & home...")
    async for health in drone.telemetry.health():
        if health.is_global_position_ok and health.is_home_position_ok:
            print("✅ GPS & Home OK")
            break

    # 1. Arm and Takeoff
    print(f"Arming and setting takeoff altitude to {ALT_M} m...")
    try:
        await drone.action.set_takeoff_altitude(ALT_M)
        await drone.action.arm()
    except ActionError as e:
        print(f"❌ Arming or Alt setting failed: {e}")
        return

    print("Taking off...")
    try:
        await drone.action.takeoff()
    except ActionError as e:
        print(f"❌ Takeoff failed: {e}. Cannot start mission.")
        return

    # Wait until altitude is close to target
    print(f"Climbing to target altitude: {ALT_M} m...")
    current_lat, current_lon = None, None
    async for pos in drone.telemetry.position():
        current_alt = pos.relative_altitude_m
        current_lat = pos.latitude_deg
        current_lon = pos.longitude_deg

        if current_alt > ALT_M * 0.95:
            print(f"✅ Reached target altitude ~{current_alt:.1f} m")
            break
        await asyncio.sleep(1.0)

    if current_lat is None or current_lon is None:
        print("❌ Failed to get current GPS coordinates after takeoff. RTL initiated.")
        await drone.action.return_to_launch()
        return

    # 2. Execute Orbit using action.do_orbit
    # The center of the orbit is the drone's current position (after the vertical climb).
    # Orbit will be clockwise (default).
    print(f"🚀 Starting {TOTAL_TIME}s orbit around ({current_lat:.5f}, {current_lon:.5f})...")
    print(f"Radius: {ORBIT_RADIUS_M}m, Speed: {ORBIT_SPEED_MPS}m/s")

    await drone.action.do_orbit(
        radius_m=ORBIT_RADIUS_M,
        velocity_ms=ORBIT_SPEED_MPS,
        yaw_behavior=OrbitYaw.HOLD_TANGENT_TO_CENTER,
        latitude_deg=current_lat,
        longitude_deg=current_lon,
    )

    # 3. Wait for the total orbit time to pass
    await asyncio.sleep(TOTAL_TIME)
    print("✅ Orbit duration complete.")

    # 4. Stop Orbit and RTL
    print("Exiting orbit and initiating RTL...")
    # The hold command is necessary to stop the continuous orbit command
    await drone.action.hold()

    await drone.action.return_to_launch()

    print("Waiting for drone to land...")
    async for in_air in drone.telemetry.in_air():
        if not in_air:
            print("✅ Drone landed successfully.")
            break
        await asyncio.sleep(1.0)

    print("Mission Complete.")


if __name__ == "__main__":
    asyncio.run(main())
# ========================

async def main():
    drone = System()
    await drone.connect(system_address="udp://:14540")
    print("Connecting...")
    async for state in drone.core.connection_state():
        if state.is_connected:
            print("✅ Connected")
            break

    print("Waiting for GPS & home...")
    async for health in drone.telemetry.health():
        if health.is_global_position_ok and health.is_home_position_ok:
            print("✅ Ready")
            break

    # 1. Arm and Takeoff
    print(f"Taking off to {ALT_M} m...")
    try:
        await drone.action.set_takeoff_altitude(ALT_M)
        await drone.action.arm()
        await drone.action.takeoff()
    except ActionError:
        print("Mission failed during takeoff phase.")
        return

    # Get current position (which is now the orbit center)
    pos = await anext(drone.telemetry.position())
    current_lat = pos.latitude_deg
    current_lon = pos.longitude_deg

    # 2. Execute Orbit using action.do_orbit
    print(f"🚀 Starting orbit: R={ORBIT_RADIUS_M}m, V={ORBIT_SPEED_MPS}m/s for {TOTAL_TIME}s")

    try:
        await drone.action.do_orbit(
            radius_m=ORBIT_RADIUS_M,
            velocity_ms=ORBIT_SPEED_MPS,
            yaw_behavior=OrbitYaw.HOLD_TANGENT_TO_CENTER,
            latitude_deg=current_lat,
            longitude_deg=current_lon,
            is_clockwise=True,
            execution_mode=OrbitExecutionMode.START_AND_STAY,
        )
    except ActionError:
        print("Orbit command failed. Initiating RTL.")
        await drone.action.return_to_launch()
        return

    # 3. Wait for the total orbit time to pass
    await asyncio.sleep(TOTAL_TIME)
    print("✅ Orbit duration complete.")

    # 4. Stop Orbit and RTL
    print("Initiating Return To Launch (RTL)...")
    await drone.action.hold()  # Stop the continuous orbit command
    await drone.action.return_to_launch()

    # Wait for final landing
    async for in_air in drone.telemetry.in_air():
        if not in_air:
            print("Mission Complete. Drone landed.")
            break
        await asyncio.sleep(1.0)


if __name__ == "__main__":
    asyncio.run(main())