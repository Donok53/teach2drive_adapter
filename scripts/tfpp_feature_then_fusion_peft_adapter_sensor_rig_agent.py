#!/usr/bin/env python3
"""Feature-then-fusion adapter agent with optional target-only LoRA PEFT state."""

from __future__ import annotations

import atexit
import json
import os
import sys
from pathlib import Path

import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from tfpp_feature_then_fusion_adapter_sensor_rig_agent import (  # noqa: E402
    FeatureThenFusionAdapterSensorRigAgent,
    _ensure_adapter_import_path,
)


def get_entry_point() -> str:
    return "FeatureThenFusionPeftAdapterSensorRigAgent"


class FeatureThenFusionPeftAdapterSensorRigAgent(FeatureThenFusionAdapterSensorRigAgent):
    def _load_adapter(self) -> None:
        super()._load_adapter()

        checkpoint_path = (
            os.environ.get("TFPP_FEATURE_THEN_FUSION_ADAPTER_CHECKPOINT")
            or os.environ.get("TFPP_ADAPTER_CHECKPOINT")
            or ""
        )
        if not checkpoint_path:
            return

        checkpoint = torch.load(Path(checkpoint_path).expanduser(), map_location=self.device)
        metadata = checkpoint.get("metadata", {})
        self._load_output_residual(checkpoint, metadata)
        peft_lora = metadata.get("peft_lora", {})
        peft_state = checkpoint.get("peft_lora_state", {})
        rank = int(peft_lora.get("rank", 0) or 0)
        if rank <= 0 or not peft_state:
            print("[FeatureThenFusionPeftAdapterSensorRigAgent] peft_lora=off", flush=True)
            return

        _ensure_adapter_import_path()
        from teach2drive_adapter.peft_lora import install_lora_adapters, load_lora_state_dict

        modules_per_net: list[list[str]] = []
        load_infos: list[dict[str, list[str]]] = []
        for net in self.nets:
            modules = install_lora_adapters(
                net,
                include=str(peft_lora.get("include", "")),
                exclude=str(peft_lora.get("exclude", "")),
                rank=rank,
                alpha=float(peft_lora.get("alpha", 16.0)),
                dropout=0.0,
            )
            load_info = load_lora_state_dict(net, peft_state, strict=False)
            modules_per_net.append(modules)
            load_infos.append(load_info)

        # v5: restore the full trained TF++ net (unfrozen backbone + adapted BatchNorm running
        # stats + LoRA base) on top of the base ensemble. Must run AFTER LoRA is installed so the
        # LoRA-wrapped keys exist. Backward compatible: legacy checkpoints have no "tfpp_state".
        tfpp_state = checkpoint.get("tfpp_state", {})
        if tfpp_state:
            tf_missing = tf_unexpected = 0
            for net in self.nets:
                m, u = net.load_state_dict(tfpp_state, strict=False)
                tf_missing += len(m)
                tf_unexpected += len(u)
            print(
                "[FeatureThenFusionPeftAdapterSensorRigAgent] tfpp_state=on (backbone+BN restored) "
                f"nets={len(self.nets)} missing={tf_missing} unexpected={tf_unexpected}",
                flush=True,
            )
        else:
            print("[FeatureThenFusionPeftAdapterSensorRigAgent] tfpp_state=off (legacy checkpoint)", flush=True)

        first_modules = modules_per_net[0] if modules_per_net else []
        unexpected = sum(len(info.get("unexpected", [])) for info in load_infos)
        missing = sum(len(info.get("missing", [])) for info in load_infos)
        print(
            "[FeatureThenFusionPeftAdapterSensorRigAgent] peft_lora=on "
            f"rank={rank} alpha={float(peft_lora.get('alpha', 16.0)):.3f} "
            f"nets={len(modules_per_net)} modules={len(first_modules)} "
            f"missing={missing} unexpected={unexpected}",
            flush=True,
        )

    def _load_output_residual(self, checkpoint, metadata) -> None:
        residual_meta = metadata.get("output_residual", {})
        aux_state = checkpoint.get("aux_state", {})
        residual_state = aux_state.get("output_residual_head", {})
        if not bool(residual_meta.get("enabled", False)) or not residual_state:
            self._output_residual_head = None
            print("[FeatureThenFusionPeftAdapterSensorRigAgent] output_residual=off", flush=True)
            return

        _ensure_adapter_import_path()
        from teach2drive_adapter.train_transfuserpp_task_feature_adapter import GatedOutputResidualHead

        raw_runtime_speed_logit_scale = os.environ.get(
            "TFPP_OUTPUT_RESIDUAL_SPEED_LOGIT_SCALE_OVERRIDE", ""
        ).strip()
        runtime_speed_logit_scale = (
            float(raw_runtime_speed_logit_scale)
            if raw_runtime_speed_logit_scale
            else float(residual_meta.get("speed_logit_scale", 1.5))
        )
        self._output_residual_head = GatedOutputResidualHead(
            fused_channels=int(residual_meta.get("context_dim", self._fused_feature_shape[0])),
            checkpoint_dim=int(residual_meta.get("checkpoint_dim", 20)),
            speed_classes=int(residual_meta.get("speed_classes", len(getattr(self.config, "target_speeds", [])) or 1)),
            hidden_dim=int(residual_meta.get("hidden_dim", 256)),
            checkpoint_scale=float(residual_meta.get("checkpoint_scale", 0.75)),
            speed_logit_scale=runtime_speed_logit_scale,
            gate_bias=float(residual_meta.get("gate_bias", -2.0)),
            dropout=0.0,
            checkpoint_lateral_only=bool(residual_meta.get("checkpoint_lateral_only", False)),
        ).to(self.device)
        missing, unexpected = self._output_residual_head.load_state_dict(residual_state, strict=False)
        self._output_residual_head.eval()
        self._output_trace_forward: dict[int, dict] = {}
        self._output_trace_handle = None
        trace_path = os.environ.get("TFPP_OUTPUT_TRACE_PATH", "").strip()
        if trace_path:
            path = Path(trace_path).expanduser()
            path.parent.mkdir(parents=True, exist_ok=True)
            self._output_trace_handle = path.open("a", encoding="utf-8", buffering=1)
            atexit.register(self._output_trace_handle.close)
        self._output_residual_blend = min(
            1.0, max(0.0, float(os.environ.get("TFPP_OUTPUT_RESIDUAL_BLEND", "1.0")))
        )
        raw_hard_gate_threshold = os.environ.get(
            "TFPP_OUTPUT_RESIDUAL_HARD_GATE_THRESHOLD", ""
        ).strip()
        self._output_residual_hard_gate_threshold = (
            float(raw_hard_gate_threshold) if raw_hard_gate_threshold else None
        )
        if (
            self._output_residual_hard_gate_threshold is not None
            and not 0.0 <= self._output_residual_hard_gate_threshold <= 1.0
        ):
            raise ValueError(
                "TFPP_OUTPUT_RESIDUAL_HARD_GATE_THRESHOLD must be in [0, 1]"
            )
        raw_stop_threshold = os.environ.get(
            "TFPP_OUTPUT_HAZARD_STOP_GATE_THRESHOLD", ""
        ).strip()
        self._output_hazard_stop_gate_threshold = (
            float(raw_stop_threshold) if raw_stop_threshold else None
        )
        if (
            self._output_hazard_stop_gate_threshold is not None
            and not 0.0 <= self._output_hazard_stop_gate_threshold <= 1.0
        ):
            raise ValueError(
                "TFPP_OUTPUT_HAZARD_STOP_GATE_THRESHOLD must be in [0, 1]"
            )
        self._output_hazard_stop_hold_frames = max(
            0, int(os.environ.get("TFPP_OUTPUT_HAZARD_STOP_HOLD_FRAMES", "0"))
        )
        self._output_hazard_stop_min_drop_mps = max(
            0.0, float(os.environ.get("TFPP_OUTPUT_HAZARD_STOP_MIN_DROP_MPS", "0.5"))
        )
        self._output_hazard_stop_min_ego_speed_mps = max(
            0.0, float(os.environ.get("TFPP_OUTPUT_HAZARD_STOP_MIN_EGO_SPEED_MPS", "0.0"))
        )
        self._output_hazard_stop_target_speed_mps = max(
            0.0, float(os.environ.get("TFPP_OUTPUT_HAZARD_STOP_TARGET_SPEED_MPS", "0.0"))
        )
        self._output_hazard_stop_hold_remaining = 0
        self._lidar_safety_enabled = os.environ.get(
            "TFPP_LIDAR_SAFETY_ENABLED", "0"
        ).strip().lower() in {"1", "true", "yes", "on"}
        self._lidar_safety_x_min_m = float(
            os.environ.get(
                "TFPP_LIDAR_SAFETY_X_MIN_M",
                str(getattr(self.config, "ego_extent_x", 2.45)),
            )
        )
        self._lidar_safety_x_max_m = float(
            os.environ.get("TFPP_LIDAR_SAFETY_X_MAX_M", "20.0")
        )
        self._lidar_safety_y_half_width_m = float(
            os.environ.get("TFPP_LIDAR_SAFETY_Y_HALF_WIDTH_M", "1.15")
        )
        self._lidar_safety_z_min_m = float(
            os.environ.get("TFPP_LIDAR_SAFETY_Z_MIN_M", "0.5")
        )
        self._lidar_safety_z_max_m = float(
            os.environ.get("TFPP_LIDAR_SAFETY_Z_MAX_M", "1.8")
        )
        self._lidar_safety_min_cluster_points = max(
            1, int(os.environ.get("TFPP_LIDAR_SAFETY_MIN_CLUSTER_POINTS", "6"))
        )
        self._lidar_safety_cluster_depth_m = float(
            os.environ.get("TFPP_LIDAR_SAFETY_CLUSTER_DEPTH_M", "0.8")
        )
        self._lidar_safety_standstill_buffer_m = float(
            os.environ.get("TFPP_LIDAR_SAFETY_STANDSTILL_BUFFER_M", "1.0")
        )
        self._lidar_safety_reaction_time_s = float(
            os.environ.get("TFPP_LIDAR_SAFETY_REACTION_TIME_S", "0.3")
        )
        self._lidar_safety_decel_mps2 = float(
            os.environ.get("TFPP_LIDAR_SAFETY_DECEL_MPS2", "4.5")
        )
        self._lidar_safety_min_speed_drop_mps = float(
            os.environ.get("TFPP_LIDAR_SAFETY_MIN_SPEED_DROP_MPS", "0.5")
        )
        raw_lidar_gate_threshold = os.environ.get(
            "TFPP_LIDAR_SAFETY_GATE_THRESHOLD", ""
        ).strip()
        self._lidar_safety_gate_threshold = (
            float(raw_lidar_gate_threshold) if raw_lidar_gate_threshold else None
        )
        self._output_residual_scope = str(residual_meta.get("scope", "per_model"))
        self._output_residual_context = str(residual_meta.get("context", "fused_mean"))
        if self._output_residual_scope == "post_ensemble":
            expected_size = int(residual_meta.get("ensemble_size", len(self.nets)) or len(self.nets))
            if expected_size != len(self.nets):
                raise ValueError(
                    f"Post-ensemble adapter was trained with {expected_size} members, "
                    f"but runtime loaded {len(self.nets)}"
                )
            self._output_residual_model_indices = None
            self._patch_post_ensemble_output_residual()
            print(
                "[FeatureThenFusionPeftAdapterSensorRigAgent] output_residual=on "
                f"scope=post_ensemble missing={len(missing)} unexpected={len(unexpected)} "
                f"checkpoint_scale={float(residual_meta.get('checkpoint_scale', 0.75)):.3f} "
                f"speed_logit_scale={runtime_speed_logit_scale:.3f} "
                f"blend={self._output_residual_blend:.3f} "
                f"hard_gate_threshold={self._output_residual_hard_gate_threshold} "
                f"hazard_stop={self._output_hazard_stop_gate_threshold}/"
                f"{self._output_hazard_stop_hold_frames}/"
                f"{self._output_hazard_stop_min_drop_mps:.3f}/"
                f"{self._output_hazard_stop_min_ego_speed_mps:.3f}/"
                f"{self._output_hazard_stop_target_speed_mps:.3f} "
                f"ensemble_size={len(self.nets)}",
                flush=True,
            )
            return
        raw_model_indices = os.environ.get("TFPP_OUTPUT_RESIDUAL_MODEL_INDICES", "").strip()
        raw_model_names = os.environ.get("TFPP_OUTPUT_RESIDUAL_MODEL_NAMES", "").strip()
        model_files = getattr(self, "_tfpp_model_file_order", None)
        if not model_files:
            model_files = [
                name
                for name in os.listdir(self.config_path)
                if name.endswith(".pth") and name.startswith("model")
            ]
        if raw_model_names:
            selected_names = {value.strip() for value in raw_model_names.split(",") if value.strip()}
            missing_names = selected_names.difference(model_files)
            if missing_names:
                raise ValueError(
                    f"Requested output-residual model files are missing: {sorted(missing_names)}; "
                    f"runtime order={model_files}"
                )
            self._output_residual_model_indices = {
                index for index, name in enumerate(model_files) if name in selected_names
            }
        else:
            self._output_residual_model_indices = (
                {int(value.strip()) for value in raw_model_indices.split(",") if value.strip()}
                if raw_model_indices
                else None
            )
        self._patch_output_residual_for_nets()
        print(
            "[FeatureThenFusionPeftAdapterSensorRigAgent] output_residual=on "
            f"missing={len(missing)} unexpected={len(unexpected)} "
            f"checkpoint_scale={float(residual_meta.get('checkpoint_scale', 0.75)):.3f} "
            f"speed_logit_scale={float(residual_meta.get('speed_logit_scale', 1.5)):.3f} "
            f"lateral_only={int(bool(residual_meta.get('checkpoint_lateral_only', False)))} "
            f"blend={self._output_residual_blend:.3f} "
            f"model_indices={sorted(self._output_residual_model_indices) if self._output_residual_model_indices is not None else 'all'} "
            f"model_names={raw_model_names or 'all'} runtime_order={model_files}",
            flush=True,
        )

    def _patch_output_residual_for_nets(self) -> None:
        if getattr(self, "_output_residual_head", None) is None:
            return
        for index, net in enumerate(self.nets):
            selected = getattr(self, "_output_residual_model_indices", None)
            if selected is not None and index not in selected:
                continue
            original_forward = net.forward

            def residual_forward(*args, _original_forward=original_forward, _index=index, **kwargs):
                output = _original_forward(*args, **kwargs)
                if not isinstance(output, (tuple, list)) or len(output) < 3:
                    return output
                fused = getattr(self, "_last_fused_by_net", {}).get(int(_index))
                if fused is None:
                    return output
                pred_target_speed = output[1]
                pred_checkpoint = output[2]
                with torch.no_grad():
                    adapted_checkpoint, adapted_speed, residual_stats = self._output_residual_head(
                        fused,
                        pred_checkpoint,
                        pred_target_speed,
                    )
                out = list(output)
                if adapted_speed is not None:
                    blend = float(getattr(self, "_output_residual_blend", 1.0))
                    out[1] = pred_target_speed + blend * (adapted_speed - pred_target_speed)
                if adapted_checkpoint is not None:
                    blend = float(getattr(self, "_output_residual_blend", 1.0))
                    out[2] = pred_checkpoint + blend * (adapted_checkpoint - pred_checkpoint)
                if getattr(self, "_output_trace_handle", None) is not None and adapted_speed is not None:
                    applied_speed = out[1]
                    self._output_trace_forward[int(_index)] = {
                        "base_logits": pred_target_speed[0].detach().float().cpu().tolist(),
                        "adapted_logits": adapted_speed[0].detach().float().cpu().tolist(),
                        "applied_logits": applied_speed[0].detach().float().cpu().tolist(),
                        "speed_gate": float(residual_stats["output_residual_speed_gate"].detach().cpu()),
                        "speed_residual_norm": float(
                            residual_stats["output_residual_speed_norm"].detach().cpu()
                        ),
                    }
                return tuple(out) if isinstance(output, tuple) else out

            net.forward = residual_forward

    def _patch_post_ensemble_output_residual(self) -> None:
        """Apply one bounded correction after SensorAgent averages all TF++ members."""

        self._post_ensemble_forward: dict[int, dict[str, torch.Tensor]] = {}
        self._post_ensemble_speed_context: dict[int, torch.Tensor] = {}
        for index, net in enumerate(self.nets):
            if self._output_residual_context == "target_speed_input":
                def capture_speed_context(_module, inputs, _index=index):
                    if inputs:
                        self._post_ensemble_speed_context[int(_index)] = inputs[0]

                net.target_speed_network.register_forward_pre_hook(capture_speed_context)
            original_forward = net.forward

            def record_forward(*args, _original_forward=original_forward, _index=index, **kwargs):
                output = _original_forward(*args, **kwargs)
                if isinstance(output, (tuple, list)) and len(output) >= 3:
                    fused = getattr(self, "_last_fused_by_net", {}).get(int(_index))
                    if fused is not None:
                        self._post_ensemble_forward[int(_index)] = {
                            "fused": fused,
                            "speed_context": self._post_ensemble_speed_context.get(int(_index)),
                            "speed_logits": output[1],
                            "checkpoint": output[2],
                        }
                return output

            net.forward = record_forward

        original_control = self.nets[0].control_pid_direct

        def post_ensemble_control(pred_checkpoints, pred_target_speed_scalar, gt_velocity):
            records = [self._post_ensemble_forward[key] for key in sorted(self._post_ensemble_forward)]
            if len(records) != len(self.nets):
                return original_control(pred_checkpoints, pred_target_speed_scalar, gt_velocity)
            fused = torch.stack([record["fused"] for record in records], dim=0).mean(dim=0)
            if self._output_residual_context == "target_speed_input":
                if any(record.get("speed_context") is None for record in records):
                    return original_control(pred_checkpoints, pred_target_speed_scalar, gt_velocity)
                output_context = torch.stack(
                    [record["speed_context"] for record in records], dim=0
                ).mean(dim=0)
            else:
                output_context = fused
            checkpoints = torch.stack([record["checkpoint"] for record in records], dim=0).mean(dim=0)
            probabilities = torch.stack(
                [torch.softmax(record["speed_logits"].float(), dim=1) for record in records],
                dim=0,
            ).mean(dim=0)
            base_log_probs = torch.log(probabilities.clamp_min(1e-8))
            with torch.no_grad():
                _, adapted_log_probs, residual_stats = self._output_residual_head(
                    output_context.float(),
                    checkpoints,
                    base_log_probs,
                )
            blend = float(getattr(self, "_output_residual_blend", 1.0))
            speed_gate = float(residual_stats["output_residual_speed_gate"].detach().cpu())
            hard_gate_threshold = getattr(
                self, "_output_residual_hard_gate_threshold", None
            )
            gate_applied = (
                blend > 0.0
                and (
                    hard_gate_threshold is None
                    or speed_gate >= float(hard_gate_threshold)
                )
            )
            if gate_applied:
                applied_log_probs = base_log_probs + blend * (
                    adapted_log_probs - base_log_probs
                )
                applied_probabilities = torch.softmax(applied_log_probs, dim=1)[0]
            else:
                # Exact identity path: avoid a log -> softmax round trip and use
                # the scalar already computed by the released SensorAgent.
                applied_log_probs = base_log_probs
                applied_probabilities = probabilities[0]
            target_speeds = torch.as_tensor(
                self.inference_target_speeds,
                dtype=applied_probabilities.dtype,
                device=applied_probabilities.device,
            )
            adapted_probabilities = torch.softmax(adapted_log_probs, dim=1)[0]
            adapted_scalar = float(torch.sum(adapted_probabilities * target_speeds).item())
            if not gate_applied:
                applied_scalar = float(pred_target_speed_scalar)
            elif bool(self.uncertainty_weight):
                if float(applied_probabilities[0]) > float(self.config.brake_uncertainty_threshold):
                    applied_scalar = float(self.inference_target_speeds[0])
                else:
                    applied_scalar = float(torch.sum(applied_probabilities * target_speeds).item())
            else:
                applied_scalar = float(self.inference_target_speeds[int(torch.argmax(applied_probabilities).item())])
            hazard_stop_triggered = False
            hazard_stop_active = False
            hazard_stop_threshold = getattr(
                self, "_output_hazard_stop_gate_threshold", None
            )
            if hazard_stop_threshold is not None:
                from teach2drive_adapter.runtime_safety import update_hazard_stop_latch

                (
                    hazard_stop_triggered,
                    hazard_stop_active,
                    self._output_hazard_stop_hold_remaining,
                ) = update_hazard_stop_latch(
                    getattr(self, "_output_hazard_stop_hold_remaining", 0),
                    speed_gate=speed_gate,
                    base_target_speed_mps=float(pred_target_speed_scalar),
                    adapted_target_speed_mps=adapted_scalar,
                    ego_speed_mps=float(torch.as_tensor(gt_velocity).reshape(-1)[0].item()),
                    gate_threshold=float(hazard_stop_threshold),
                    min_speed_drop_mps=float(self._output_hazard_stop_min_drop_mps),
                    min_ego_speed_mps=float(self._output_hazard_stop_min_ego_speed_mps),
                    hold_frames=int(self._output_hazard_stop_hold_frames),
                )
                if hazard_stop_active:
                    applied_scalar = float(self._output_hazard_stop_target_speed_mps)
            lidar_safety_active = False
            lidar_safety_nearest_x_m = None
            lidar_safety_points = 0
            lidar_safety_target_speed_mps = float(applied_scalar)
            lidar_gate_threshold = getattr(
                self, "_lidar_safety_gate_threshold", None
            )
            lidar_gate_allows = (
                lidar_gate_threshold is None
                or speed_gate >= float(lidar_gate_threshold)
            )
            if (
                getattr(self, "_lidar_safety_enabled", False)
                and lidar_gate_allows
                and getattr(self, "lidar_buffer", None)
            ):
                from teach2drive_adapter.runtime_safety import (
                    lidar_forward_safe_target_speed,
                )

                (
                    lidar_safety_target_speed_mps,
                    lidar_safety_nearest_x_m,
                    lidar_safety_points,
                    lidar_safety_active,
                ) = lidar_forward_safe_target_speed(
                    self.lidar_buffer[-1],
                    base_target_speed_mps=float(applied_scalar),
                    ego_speed_mps=float(torch.as_tensor(gt_velocity).reshape(-1)[0].item()),
                    x_min_m=self._lidar_safety_x_min_m,
                    x_max_m=self._lidar_safety_x_max_m,
                    y_half_width_m=self._lidar_safety_y_half_width_m,
                    z_min_m=self._lidar_safety_z_min_m,
                    z_max_m=self._lidar_safety_z_max_m,
                    min_cluster_points=self._lidar_safety_min_cluster_points,
                    cluster_depth_m=self._lidar_safety_cluster_depth_m,
                    standstill_buffer_m=self._lidar_safety_standstill_buffer_m,
                    reaction_time_s=self._lidar_safety_reaction_time_s,
                    comfortable_decel_mps2=self._lidar_safety_decel_mps2,
                    min_speed_drop_mps=self._lidar_safety_min_speed_drop_mps,
                )
                if lidar_safety_active:
                    applied_scalar = float(lidar_safety_target_speed_mps)
            if getattr(self, "_output_trace_handle", None) is not None:
                self._output_trace_forward[0] = {
                    "scope": "post_ensemble",
                    "base_logits": base_log_probs[0].detach().float().cpu().tolist(),
                    "adapted_logits": adapted_log_probs[0].detach().float().cpu().tolist(),
                    "applied_logits": applied_log_probs[0].detach().float().cpu().tolist(),
                    "base_probabilities": probabilities[0].detach().float().cpu().tolist(),
                    "applied_probabilities": applied_probabilities.detach().float().cpu().tolist(),
                    "base_checkpoints": checkpoints[0].detach().float().cpu().tolist(),
                    "base_target_speed_scalar": float(pred_target_speed_scalar),
                    "adapted_target_speed_scalar": adapted_scalar,
                    "applied_target_speed_scalar": float(applied_scalar),
                    "speed_gate": speed_gate,
                    "hard_gate_threshold": hard_gate_threshold,
                    "gate_applied": bool(gate_applied),
                    "hazard_stop_triggered": bool(hazard_stop_triggered),
                    "hazard_stop_active": bool(hazard_stop_active),
                    "hazard_stop_hold_remaining": int(
                        getattr(self, "_output_hazard_stop_hold_remaining", 0)
                    ),
                    "hazard_stop_target_speed_mps": float(
                        getattr(self, "_output_hazard_stop_target_speed_mps", 0.0)
                    ),
                    "lidar_safety_active": bool(lidar_safety_active),
                    "lidar_safety_gate_threshold": lidar_gate_threshold,
                    "lidar_safety_gate_allows": bool(lidar_gate_allows),
                    "lidar_safety_nearest_x_m": lidar_safety_nearest_x_m,
                    "lidar_safety_points": int(lidar_safety_points),
                    "lidar_safety_target_speed_mps": float(
                        lidar_safety_target_speed_mps
                    ),
                    "speed_residual_norm": float(
                        residual_stats["output_residual_speed_norm"].detach().cpu()
                    ),
                }
            return original_control(pred_checkpoints, applied_scalar, gt_velocity)

        self.nets[0].control_pid_direct = post_ensemble_control

    @staticmethod
    def _trace_speed(input_data) -> float | None:
        try:
            value = input_data.get("speed")
            if isinstance(value, (tuple, list)) and len(value) > 1:
                value = value[1]
            if isinstance(value, dict):
                value = value.get("speed")
            return float(value)
        except (AttributeError, TypeError, ValueError):
            return None

    @staticmethod
    def _trace_imu(input_data) -> dict[str, float | None]:
        result: dict[str, float | None] = {"yaw_rate_rps": None, "compass_rad": None}
        try:
            value = input_data.get("imu")
            if isinstance(value, (tuple, list)) and len(value) > 1:
                value = value[1]
            flat = torch.as_tensor(value).detach().reshape(-1)
            if int(flat.numel()) >= 6 and bool(torch.isfinite(flat[5])):
                result["yaw_rate_rps"] = float(flat[5])
            if int(flat.numel()) >= 7 and bool(torch.isfinite(flat[6])):
                result["compass_rad"] = float(flat[6])
        except (AttributeError, RuntimeError, TypeError, ValueError):
            pass
        return result

    def run_step(self, input_data, timestamp, sensors=None):
        if hasattr(self, "_output_trace_forward"):
            self._output_trace_forward.clear()
        if hasattr(self, "_post_ensemble_forward"):
            self._post_ensemble_forward.clear()
        control = super().run_step(input_data, timestamp, sensors=sensors)
        handle = getattr(self, "_output_trace_handle", None)
        if handle is not None:
            forwards = [self._output_trace_forward[key] for key in sorted(self._output_trace_forward)]
            record = {
                "step": int(getattr(self, "step", -1)),
                "timestamp": float(timestamp),
                "ego_speed_mps": self._trace_speed(input_data),
                "blend": float(getattr(self, "_output_residual_blend", 1.0)),
                "target_speeds_mps": [float(value) for value in getattr(self, "inference_target_speeds", [])],
                "models": forwards,
                "control": {
                    "steer": float(control.steer),
                    "throttle": float(control.throttle),
                    "brake": float(control.brake),
                },
            }
            record.update(self._trace_imu(input_data))
            handle.write(json.dumps(record, separators=(",", ":")) + "\n")
        return control
