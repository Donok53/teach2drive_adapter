#!/usr/bin/env python3
"""TF++ ensemble with checkpoint-specific pre-fusion SE(3) conditioning.

This agent restores the ``pre_only`` and ``pre_post`` placement-ablation
checkpoints.  It deliberately fails setup when checkpoint metadata, released
TF++ member order, or stage dimensions do not match the online network.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch

from tfpp_sensor_rig_agent import SensorRigAgent


def get_entry_point() -> str:
    return "EnsembleSE3PlacementSensorRigAgent"


class EnsembleSE3PlacementSensorRigAgent(SensorRigAgent):
    def setup(self, path_to_conf_file, route_index=None, traffic_manager=None):
        super().setup(path_to_conf_file, route_index=route_index, traffic_manager=traffic_manager)
        self._restore_placement_adapters()

    def _restore_placement_adapters(self) -> None:
        raw = os.environ.get("TFPP_ENSEMBLE_SE3_PLACEMENT_CHECKPOINTS", "")
        paths = [Path(value).expanduser() for value in raw.split(os.pathsep) if value.strip()]
        if len(paths) != len(self.nets):
            raise ValueError(
                "TFPP_ENSEMBLE_SE3_PLACEMENT_CHECKPOINTS must contain "
                f"{len(self.nets)} colon-separated paths in TFPP_MODEL_ORDER; got {len(paths)}"
            )

        expected_variant = os.environ.get("TFPP_SE3_PLACEMENT_VARIANT", "").strip()
        if expected_variant not in {"pre_only", "pre_post"}:
            raise ValueError(
                "TFPP_SE3_PLACEMENT_VARIANT must be exactly pre_only or pre_post; "
                f"got {expected_variant!r}"
            )

        root = Path(
            os.environ.get("ADAPTER_ROOT", "/home/byeongjae/code/teach2drive_adapter")
        ).expanduser()
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from teach2drive_adapter.calibration_conditioning import (
            MultiStageSensorCalibrationConditioner,
        )
        from teach2drive_adapter.train_ensemble_pre_fusion_calibration import (
            _install_pre_fusion_conditioner,
        )
        from teach2drive_adapter.train_spatial_calibration_adapter import (
            SpatialCalibrationAdapter,
        )

        model_order = list(getattr(self, "_tfpp_model_file_order", []))
        self._ensemble_pre_conditioners = []
        self._ensemble_post_adapters = []

        for index, (net, path) in enumerate(zip(self.nets, paths)):
            if not path.is_file():
                raise FileNotFoundError(f"missing placement checkpoint: {path}")
            checkpoint = torch.load(path, map_location=self.device)
            metadata = checkpoint.get("metadata", {})
            if metadata.get("mode") != "tfpp_sensor_se3_placement_ablation":
                raise ValueError(f"unexpected checkpoint mode in {path}: {metadata.get('mode')!r}")
            variant = str(metadata.get("variant", ""))
            if variant != expected_variant:
                raise ValueError(
                    f"variant mismatch for {path}: checkpoint={variant!r} expected={expected_variant!r}"
                )

            args = metadata.get("args", {})
            checkpoint_model = Path(str(args.get("checkpoint", ""))).name
            if model_order:
                expected_model = model_order[index]
                if checkpoint_model != expected_model:
                    raise ValueError(
                        f"TF++ member mismatch at net={index}: checkpoint metadata={checkpoint_model!r} "
                        f"loaded model={expected_model!r}"
                    )

            stage_channels = {
                str(name): int(channels)
                for name, channels in metadata.get("stage_channels", {}).items()
            }
            online_stage_channels = {
                f"layer_{stage}": int(gpt.n_embd)
                for stage, gpt in enumerate(net.backbone.transformers)
            }
            if stage_channels != online_stage_channels:
                raise ValueError(
                    f"fusion-stage mismatch for {path}: checkpoint={stage_channels} "
                    f"online={online_stage_channels}"
                )

            conditioner = MultiStageSensorCalibrationConditioner(
                stage_channels,
                actual_camera_pose=metadata["actual_pose"],
                canonical_camera_pose=metadata["canonical_pose"],
                actual_lidar_pose=metadata["actual_lidar_pose"],
                canonical_lidar_pose=metadata["canonical_lidar_pose"],
                actual_fov_deg=float(metadata.get("actual_fov", 110.0)),
                canonical_fov_deg=float(metadata.get("canonical_fov", 110.0)),
                hidden_dim=int(args.get("pre_hidden_dim", 64)),
            ).to(self.device)
            conditioner.load_state_dict(checkpoint["pre_model_state"], strict=True)
            conditioner.eval()
            _install_pre_fusion_conditioner(net, conditioner)
            self._ensemble_pre_conditioners.append(conditioner)

            post_adapter = None
            if variant == "pre_post":
                feature_shapes = {
                    str(name): tuple(int(value) for value in shape)
                    for name, shape in metadata.get("post_feature_shapes", {}).items()
                }
                if set(feature_shapes) != {"fused"}:
                    raise ValueError(
                        f"pre_post checkpoint lacks exact post_feature_shapes in {path}: "
                        f"{feature_shapes}"
                    )
                post_adapter = SpatialCalibrationAdapter(
                    feature_shapes,
                    metadata["actual_pose"],
                    metadata["canonical_pose"],
                    actual_fov=float(metadata.get("actual_fov", 110.0)),
                    canonical_fov=float(metadata.get("canonical_fov", 110.0)),
                    hidden_channels=int(args.get("post_hidden_channels", 64)),
                    actual_lidar_pose=metadata["actual_lidar_pose"],
                    canonical_lidar_pose=metadata["canonical_lidar_pose"],
                ).to(self.device)
                post_state = checkpoint.get("post_model_state")
                if not isinstance(post_state, dict):
                    raise ValueError(f"pre_post checkpoint has no post_model_state: {path}")
                post_adapter.load_state_dict(post_state, strict=True)
                post_adapter.eval()

                backbone = net.backbone
                original_forward = backbone.forward

                def adapted_forward(
                    *forward_args,
                    _original=original_forward,
                    _adapter=post_adapter,
                    **forward_kwargs,
                ):
                    output = _original(*forward_args, **forward_kwargs)
                    if not isinstance(output, (tuple, list)) or len(output) < 2:
                        raise TypeError("TF++ backbone output no longer exposes fused feature at index 1")
                    fused = _adapter.adapt("fused", output[1].float()).to(dtype=output[1].dtype)
                    if isinstance(output, tuple):
                        return (output[0], fused, *output[2:])
                    result = list(output)
                    result[1] = fused
                    return result

                backbone.forward = adapted_forward
            self._ensemble_post_adapters.append(post_adapter)
            print(
                f"[EnsembleSE3PlacementSensorRigAgent] net={index} variant={variant} "
                f"tfpp={checkpoint_model} adapter={path} epoch={checkpoint.get('epoch')}",
                flush=True,
            )

        print(
            f"[EnsembleSE3PlacementSensorRigAgent] restored variant={expected_variant} "
            f"members={len(self.nets)} pre_fusion=on "
            f"post_fusion={'on' if expected_variant == 'pre_post' else 'off'}",
            flush=True,
        )
