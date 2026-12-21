from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .cache_transfuserpp_se3_pair_features import PdmLiteDualSensorDataset
from .disentangled_sensor_feature_adapter import (
    FeatureOnlyPostAdapter,
    MultiStageDisentangledSensorAdapter,
    install_sensor_feature_adapters,
    restore_sensor_feature_adapters,
)
from .train_disentangled_sensor_feature_vehicle_adapter import (
    _load_post_state,
    _load_sensor_states,
)
from .train_ensemble_spatial_calibration import planner_from_fused
from .train_spatial_calibration_adapter import _parse_pose
from .transfuserpp_bridge import load_transfuserpp, prepare_transfuserpp_inputs


def cache(args: argparse.Namespace) -> None:
    output = Path(args.output).expanduser()
    output.mkdir(parents=True, exist_ok=True)
    complete = output / "CACHE_COMPLETE"
    if complete.exists():
        print(f"already complete: {output}", flush=True)
        return

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    dataset = PdmLiteDualSensorDataset(
        args.pdm_dual_root,
        args.source_image_dir,
        args.target_image_dir,
        args.source_lidar_dir,
        args.target_lidar_dir,
        tuple(args.image_size),
        args.lidar_size,
        max_samples=args.max_samples,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )
    net, config, load_info = load_transfuserpp(
        args.garage_root,
        args.team_config,
        device=device,
        checkpoint=args.checkpoint,
    )
    net.eval()
    for parameter in net.parameters():
        parameter.requires_grad_(False)
    stage_channels = {
        f"layer_{index}": int(gpt.n_embd)
        for index, gpt in enumerate(net.backbone.transformers)
    }
    adapters = MultiStageDisentangledSensorAdapter(
        stage_channels,
        image_anchor_size=(config.img_vert_anchors, config.img_horz_anchors),
        lidar_anchor_size=(config.lidar_vert_anchors, config.lidar_horz_anchors),
        actual_camera_pose=args.actual_pose,
        canonical_camera_pose=args.canonical_pose,
        actual_lidar_pose=args.actual_lidar_pose,
        canonical_lidar_pose=args.canonical_lidar_pose,
        actual_fov_deg=args.actual_fov,
        canonical_fov_deg=args.canonical_fov,
        hidden_channels=args.sensor_hidden_channels,
        use_lidar_pose_condition=not args.no_lidar_pose_condition,
    ).to(device)
    _load_sensor_states(
        adapters,
        args.camera_adapter_checkpoint,
        args.lidar_adapter_checkpoint,
        device,
    )
    adapters.set_enabled(camera=True, lidar=True)
    adapters.eval()

    post_adapter = None
    if args.use_post:
        if not args.post_adapter_checkpoint:
            raise ValueError("--use-post requires --post-adapter-checkpoint")
        post_adapter = FeatureOnlyPostAdapter(
            args.fused_channels, args.post_hidden_channels
        ).to(device)
        _load_post_state(post_adapter, args.post_adapter_checkpoint, device)
        post_adapter.eval()

    count = len(dataset)
    checkpoint = np.lib.format.open_memmap(
        output / "checkpoint.npy", mode="w+", dtype=np.float32, shape=(count, 10, 2)
    )
    speed_logits = np.lib.format.open_memmap(
        output / "speed_logits.npy", mode="w+", dtype=np.float32, shape=(count, 8)
    )
    episode = np.lib.format.open_memmap(
        output / "sample_episode.npy", mode="w+", dtype=np.int64, shape=(count,)
    )
    frame = np.lib.format.open_memmap(
        output / "sample_frame.npy", mode="w+", dtype=np.int64, shape=(count,)
    )
    installed = install_sensor_feature_adapters(net, adapters)
    started = time.time()
    try:
        with torch.inference_mode():
            for step, batch in enumerate(loader, 1):
                scalar = batch["scalar"].to(device, non_blocking=True).float()
                camera = batch["camera"].to(device, non_blocking=True).float()
                lidar = batch["lidar"].to(device, non_blocking=True).float()
                command = batch["command"].to(device, non_blocking=True).float()
                inputs = prepare_transfuserpp_inputs(
                    scalar=scalar,
                    camera=camera,
                    lidar=lidar,
                    cameras=["front"],
                    config=config,
                    command_mode="target_angle",
                    tfpp_camera="front",
                    command_override=command,
                )
                _features, fused, _image_grid = net.backbone(
                    inputs["rgb"], inputs["lidar_bev"]
                )
                if post_adapter is not None:
                    fused, _delta = post_adapter(fused)
                pred_checkpoint, pred_speed_logits = planner_from_fused(
                    net,
                    config,
                    fused,
                    inputs["target_point"],
                    inputs["ego_vel"],
                    inputs["command"],
                )
                indices = batch["index"].numpy().astype(np.int64)
                checkpoint[indices] = pred_checkpoint.float().cpu().numpy()
                speed_logits[indices] = pred_speed_logits.float().cpu().numpy()
                episode[indices] = batch["episode_idx"].numpy()
                frame[indices] = batch["frame_idx"].numpy()
                if step % args.log_every == 0 or step == len(loader):
                    done = min(step * args.batch_size, count)
                    print(
                        f"cache batch={step}/{len(loader)} samples={done}/{count} "
                        f"elapsed_sec={time.time() - started:.1f}",
                        flush=True,
                    )
    finally:
        restore_sensor_feature_adapters(net, installed)
    for array in (checkpoint, speed_logits, episode, frame):
        array.flush()
    metadata = {
        "mode": "tfv5_disentangled_ensemble_member_policy_cache",
        "checkpoint": args.checkpoint,
        "camera_adapter_checkpoint": args.camera_adapter_checkpoint,
        "lidar_adapter_checkpoint": args.lidar_adapter_checkpoint,
        "post_adapter_checkpoint": args.post_adapter_checkpoint if args.use_post else "",
        "use_post": bool(args.use_post),
        "samples": count,
        "tfpp_load_info": load_info,
        "elapsed_sec": time.time() - started,
        "source_image_dir": args.source_image_dir,
        "source_lidar_dir": args.source_lidar_dir,
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    complete.touch()
    print(json.dumps(metadata, indent=2), flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Cache one frozen TFv5 member after separated sensor adapters"
    )
    parser.add_argument("--pdm-dual-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--garage-root", required=True)
    parser.add_argument("--team-config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--camera-adapter-checkpoint", required=True)
    parser.add_argument("--lidar-adapter-checkpoint", required=True)
    parser.add_argument("--post-adapter-checkpoint", default="")
    parser.add_argument("--use-post", action="store_true")
    parser.add_argument("--source-image-dir", default="rgb")
    parser.add_argument("--target-image-dir", default="rgb_canonical")
    parser.add_argument("--source-lidar-dir", default="lidar")
    parser.add_argument("--target-lidar-dir", default="lidar_canonical")
    parser.add_argument("--image-size", type=int, nargs=2, default=[1024, 512])
    parser.add_argument("--lidar-size", type=int, default=256)
    parser.add_argument(
        "--actual-pose", type=_parse_pose, default=_parse_pose("1.25,0,1.95,0,0,0")
    )
    parser.add_argument(
        "--canonical-pose", type=_parse_pose, default=_parse_pose("-1.5,0,2.0,0,0,0")
    )
    parser.add_argument(
        "--actual-lidar-pose",
        type=_parse_pose,
        default=_parse_pose("0.2,0,2.35,0,0,-90"),
    )
    parser.add_argument(
        "--canonical-lidar-pose",
        type=_parse_pose,
        default=_parse_pose("0,0,2.5,0,0,-90"),
    )
    parser.add_argument("--actual-fov", type=float, default=110.0)
    parser.add_argument("--canonical-fov", type=float, default=110.0)
    parser.add_argument("--sensor-hidden-channels", type=int, default=64)
    parser.add_argument("--post-hidden-channels", type=int, default=64)
    parser.add_argument("--fused-channels", type=int, default=1512)
    parser.add_argument("--no-lidar-pose-condition", action="store_true")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--cpu", action="store_true")
    return parser


def main() -> None:
    cache(build_parser().parse_args())


if __name__ == "__main__":
    main()
