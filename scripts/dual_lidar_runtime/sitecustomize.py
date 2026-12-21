"""Collection-only Leaderboard allowance for the added second LiDAR."""

for module_name in (
    "leaderboard.autoagents.agent_wrapper_local",
    "leaderboard.autoagents.agent_wrapper",
):
    try:
        module = __import__(module_name, fromlist=["QUALIFIER_SENSORS_LIMITS"])
        module.QUALIFIER_SENSORS_LIMITS["sensor.lidar.ray_cast"] = 2
    except Exception:
        pass
