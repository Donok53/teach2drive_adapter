"""Process-local Bench2Drive overrides enabled only by the DL2 launcher.

Bench2Drive's RouteScenario hard-codes the Lincoln MKZ blueprint.  The launcher
places this directory first on PYTHONPATH and sets EGO_VEHICLE_MODEL so only the
hero spawn is replaced. Scenario traffic and scoring code remain unchanged.
"""

from __future__ import annotations

import os
import socket
import subprocess


def _install_external_carla_override() -> None:
    """Use the CARLA server started by the DL2 host launcher."""
    if os.environ.get("B2D_EXTERNAL_CARLA", "") != "1":
        return

    original = subprocess.Popen
    original_bind = socket.socket.bind
    external_port_text = os.environ.get("B2D_EXTERNAL_CARLA_PORT", "")
    external_port = int(external_port_text) if external_port_text else None
    bypassed_port_probe = False

    def bind(sock, address):
        nonlocal bypassed_port_probe
        host, port = address[:2]
        if (
            not bypassed_port_probe
            and external_port is not None
            and host == "localhost"
            and port == external_port
        ):
            bypassed_port_probe = True
            return None
        return original_bind(sock, address)

    def popen(command, *args, **kwargs):
        command_text = command if isinstance(command, str) else " ".join(map(str, command))
        if "CarlaUE4.sh" in command_text:
            print(
                "[Bench2Drive external CARLA] using host server; "
                "suppressing container server launch",
                flush=True,
            )
            return original("exec sleep 1000000", *args, **kwargs)
        return original(command, *args, **kwargs)

    subprocess.Popen = popen
    socket.socket.bind = bind


def _install_ego_vehicle_override() -> None:
    requested = os.environ.get("EGO_VEHICLE_MODEL", "").strip()
    if not requested:
        return

    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider

    original = CarlaDataProvider.request_new_actor

    def request_new_actor(
        model,
        spawn_point,
        rolename="scenario",
        autopilot=False,
        random_location=False,
        color=None,
        actor_category="car",
        attribute_filter=None,
        tick=True,
    ):
        if rolename == "hero" and model == "vehicle.lincoln.mkz_2020":
            print(
                "[Bench2Drive ego override] "
                f"{model} -> {requested} rolename={rolename}",
                flush=True,
            )
            model = requested
        return original(
            model,
            spawn_point,
            rolename=rolename,
            autopilot=autopilot,
            random_location=random_location,
            color=color,
            actor_category=actor_category,
            attribute_filter=attribute_filter,
            tick=tick,
        )

    CarlaDataProvider.request_new_actor = staticmethod(request_new_actor)


_install_external_carla_override()
_install_ego_vehicle_override()
