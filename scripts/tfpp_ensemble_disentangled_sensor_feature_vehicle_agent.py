#!/usr/bin/env python3
"""TFv5 ensemble with separated camera/LiDAR feature and final post adapters."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch

from tfpp_sensor_rig_agent import SensorRigAgent


def get_entry_point() -> str:
    return "EnsembleDisentangledSensorFeatureAgent"


def _torch_load(path: Path, device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


class EnsembleDisentangledSensorFeatureAgent(SensorRigAgent):
    def setup(self, path_to_conf_file, route_index=None, traffic_manager=None):
        super().setup(path_to_conf_file, route_index=route_index, traffic_manager=traffic_manager)
        self._restore_disentangled_adapters()

    def _restore_disentangled_adapters(self) -> None:
        raw = os.environ.get("TFPP_ENSEMBLE_DISENTANGLED_CHECKPOINTS", "")
        paths = [Path(value).expanduser() for value in raw.split(os.pathsep) if value.strip()]
        if len(paths) != len(self.nets):
            raise ValueError(
                "TFPP_ENSEMBLE_DISENTANGLED_CHECKPOINTS must contain "
                f"{len(self.nets)} colon-separated post-stage checkpoints; got {len(paths)}"
            )
        disable_post = os.environ.get("TFPP_DISENTANGLED_DISABLE_POST", "0") == "1"
        root = Path(
            os.environ.get("ADAPTER_ROOT", "/home/byeongjae/code/teach2drive_adapter")
        ).expanduser()
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from teach2drive_adapter.disentangled_sensor_feature_adapter import (
            FeatureOnlyPostAdapter,
            MultiStageDisentangledSensorAdapter,
            install_sensor_feature_adapters,
        )

        model_order = list(getattr(self, "_tfpp_model_file_order", []))
        self._ensemble_disentangled_adapters = []
        self._ensemble_disentangled_installs = []
        self._ensemble_feature_only_post_adapters = []
        self._ensemble_vehicle_adapters = []
        for index, (net, path) in enumerate(zip(self.nets, paths)):
            if not path.is_file():
                raise FileNotFoundError(f"missing disentangled adapter checkpoint: {path}")
            checkpoint = _torch_load(path, self.device)
            metadata = checkpoint.get("metadata", {})
            if metadata.get("mode") != "tfpp_disentangled_sensor_feature_adapter":
                raise ValueError(
                    f"unexpected checkpoint mode in {path}: {metadata.get('mode')!r}"
                )
            checkpoint_stage = checkpoint.get("stage")
            metadata_stage = metadata.get("stage")
            valid_post = checkpoint_stage == "post" and metadata_stage == "post"
            valid_vehicle = (
                checkpoint_stage == "vehicle" and metadata_stage == "vehicle"
            )
            valid_sensor_only = (
                disable_post
                and checkpoint_stage == "sensor_only"
                and metadata_stage == "sensor_only"
            )
            if not (valid_post or valid_vehicle or valid_sensor_only):
                raise ValueError(
                    "runtime requires a post/vehicle-stage checkpoint, or a sensor_only "
                    f"checkpoint with TFPP_DISENTANGLED_DISABLE_POST=1: {path}"
                )
            args = metadata.get("args", {})
            checkpoint_model = Path(str(args.get("checkpoint", ""))).name
            if model_order and checkpoint_model != model_order[index]:
                raise ValueError(
                    f"TFv5 member mismatch net={index}: adapter={checkpoint_model!r} "
                    f"loaded={model_order[index]!r}"
                )
            stage_channels = {
                str(name): int(channels)
                for name, channels in metadata.get("stage_channels", {}).items()
            }
            online_channels = {
                f"layer_{stage}": int(gpt.n_embd)
                for stage, gpt in enumerate(net.backbone.transformers)
            }
            if stage_channels != online_channels:
                raise ValueError(
                    f"fusion stage mismatch for {path}: checkpoint={stage_channels} "
                    f"online={online_channels}"
                )
            adapters = MultiStageDisentangledSensorAdapter(
                stage_channels,
                image_anchor_size=tuple(metadata["image_anchor_size"]),
                lidar_anchor_size=tuple(metadata["lidar_anchor_size"]),
                actual_camera_pose=metadata["actual_pose"],
                canonical_camera_pose=metadata["canonical_pose"],
                actual_lidar_pose=metadata["actual_lidar_pose"],
                canonical_lidar_pose=metadata["canonical_lidar_pose"],
                actual_fov_deg=float(metadata.get("actual_fov", 110.0)),
                canonical_fov_deg=float(metadata.get("canonical_fov", 110.0)),
                hidden_channels=int(args.get("sensor_hidden_channels", 64)),
                use_lidar_pose_condition=bool(
                    metadata.get("use_lidar_pose_condition", True)
                ),
            ).to(self.device)
            camera_state = checkpoint.get("camera_model_state")
            lidar_state = checkpoint.get("lidar_model_state")
            if not isinstance(camera_state, dict) or not isinstance(lidar_state, dict):
                raise ValueError(f"composed checkpoint lacks sensor adapter states: {path}")
            adapters.camera.load_state_dict(camera_state, strict=True)
            adapters.lidar.load_state_dict(lidar_state, strict=True)
            adapters.set_enabled(camera=True, lidar=True)
            adapters.eval()
            installed = install_sensor_feature_adapters(net, adapters)

            post_adapter = None
            vehicle_adapter = None
            if not disable_post:
                post_state = checkpoint.get("post_model_state")
                if not isinstance(post_state, dict):
                    raise ValueError(f"composed checkpoint lacks post adapter state: {path}")
                post_adapter = FeatureOnlyPostAdapter(
                    channels=int(net.backbone.num_features),
                    hidden_channels=int(args.get("post_hidden_channels", 64)),
                ).to(self.device)
                post_adapter.load_state_dict(post_state, strict=True)
                post_adapter.eval()
                if valid_vehicle:
                    vehicle_state = checkpoint.get("vehicle_model_state")
                    if not isinstance(vehicle_state, dict):
                        raise ValueError(
                            f"vehicle checkpoint lacks vehicle adapter state: {path}"
                        )
                    vehicle_adapter = FeatureOnlyPostAdapter(
                        channels=int(net.backbone.num_features),
                        hidden_channels=int(args.get("vehicle_hidden_channels", 64)),
                    ).to(self.device)
                    vehicle_adapter.load_state_dict(vehicle_state, strict=True)
                    vehicle_adapter.eval()
                backbone = net.backbone
                original_forward = backbone.forward

                def post_adapted_forward(
                    *forward_args,
                    _original=original_forward,
                    _adapter=post_adapter,
                    _vehicle=vehicle_adapter,
                    **forward_kwargs,
                ):
                    output = _original(*forward_args, **forward_kwargs)
                    if not isinstance(output, (tuple, list)) or len(output) < 2:
                        raise TypeError("TFv5 backbone no longer exposes fused feature at index 1")
                    fused, _residual = _adapter(output[1].float())
                    if _vehicle is not None:
                        fused, _vehicle_residual = _vehicle(fused)
                    fused = fused.to(dtype=output[1].dtype)
                    if isinstance(output, tuple):
                        return (output[0], fused, *output[2:])
                    result = list(output)
                    result[1] = fused
                    return result

                backbone.forward = post_adapted_forward

            self._ensemble_disentangled_adapters.append(adapters)
            self._ensemble_disentangled_installs.append(installed)
            self._ensemble_feature_only_post_adapters.append(post_adapter)
            self._ensemble_vehicle_adapters.append(vehicle_adapter)
            print(
                f"[EnsembleDisentangledSensorFeatureAgent] net={index} "
                f"tfv5={checkpoint_model} adapter={path} epoch={checkpoint.get('epoch')} "
                f"camera=on lidar=on post={'off' if disable_post else 'on'} "
                f"vehicle={'on' if vehicle_adapter is not None else 'off'}",
                flush=True,
            )
