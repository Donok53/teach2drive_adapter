from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .cache_transfuserpp_se3_pair_features import (
    PairedProfileDataset,
    PdmLiteDualSensorDataset,
)
from .data import Teach2DriveIndexDataset
from .transfuserpp_bridge import load_transfuserpp, prepare_transfuserpp_inputs


def _write_metadata(root: Path, payload: dict) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "metadata.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def cache(args: argparse.Namespace) -> None:
    output = Path(args.output_root).expanduser()
    roots = {view: output / view for view in ("source", "target")}
    for root in roots.values():
        root.mkdir(parents=True, exist_ok=True)
    if args.pdm_dual_root:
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
    elif args.paired_root:
        dataset = PairedProfileDataset(
            args.paired_root,
            args.source_profile,
            args.target_profile,
            args.source_camera,
            args.target_camera,
            tuple(args.image_size),
            args.lidar_size,
            max_samples=args.max_samples,
        )
    else:
        missing = [
            name
            for name, value in (
                ("--index", args.index),
                ("--episode-root-override", args.episode_root_override),
                ("--teacher-view-root", args.teacher_view_root),
            )
            if not value
        ]
        if missing:
            raise ValueError(
                "legacy paired caching requires " + ", ".join(missing)
            )
        with np.load(Path(args.index).expanduser(), allow_pickle=True) as arrays:
            sample_count = int(len(arrays["scalar_features"]))
        indices = np.arange(sample_count, dtype=np.int64)
        if args.max_samples > 0:
            indices = indices[: args.max_samples]
        dataset = Teach2DriveIndexDataset(
            args.index,
            indices=indices,
            cameras=["front"],
            image_size=tuple(args.image_size),
            lidar_size=args.lidar_size,
            episode_root_override=args.episode_root_override,
            teacher_view_root=args.teacher_view_root,
            teacher_view_dirname=args.teacher_view_dirname,
            teacher_view_camera="front",
            strict_sensor_geometry=True,
        )
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    net, config, load_info = load_transfuserpp(
        args.garage_root, args.team_config, device=device, checkpoint=args.checkpoint
    )
    net.eval()
    for parameter in net.parameters():
        parameter.requires_grad_(False)
    captured: dict[str, torch.Tensor] = {}

    def hook(_module, _inputs, output_value):
        if not isinstance(output_value, (tuple, list)) or len(output_value) < 2:
            raise RuntimeError("TF++ backbone did not return a fused tensor")
        captured["fused"] = output_value[1]

    handle = net.backbone.register_forward_hook(hook)
    dtype = np.float16 if args.dtype == "float16" else np.float32
    stores: dict[str, dict[str, np.memmap]] = {view: {} for view in roots}
    index_stores = {
        view: {
            key: np.lib.format.open_memmap(
                roots[view] / f"sample_{key}.npy", mode="w+", dtype=np.int64,
                shape=(len(dataset),),
            )
            for key in ("episode", "frame", "index")
        }
        for view in roots
    }
    common = {
        "mode": "tfpp_checkpoint_specific_calibration_cache",
        "pdm_dual_root": (
            str(Path(args.pdm_dual_root).expanduser()) if args.pdm_dual_root else ""
        ),
        "source_image_dir": args.source_image_dir if args.pdm_dual_root else "",
        "target_image_dir": args.target_image_dir if args.pdm_dual_root else "",
        "source_lidar_dir": args.source_lidar_dir if args.pdm_dual_root else "",
        "target_lidar_dir": args.target_lidar_dir if args.pdm_dual_root else "",
        "paired_root": str(Path(args.paired_root).expanduser()) if args.paired_root else "",
        "index": str(Path(args.index).expanduser()) if args.index else "",
        "episode_root_override": (
            str(Path(args.episode_root_override).expanduser())
            if args.episode_root_override else ""
        ),
        "teacher_view_root": (
            str(Path(args.teacher_view_root).expanduser())
            if args.teacher_view_root else ""
        ),
        "teacher_view_dirname": args.teacher_view_dirname,
        "source_profile": args.source_profile,
        "target_profile": args.target_profile,
        "source_camera": args.source_camera,
        "target_camera": args.target_camera,
        "checkpoint": str(Path(args.checkpoint).expanduser()),
        "load_info": load_info,
        "samples": len(dataset),
        "image_size": list(args.image_size),
        "lidar_size": args.lidar_size,
        "target_speeds": list(getattr(config, "target_speeds", [])),
    }
    cursor, start = 0, time.time()
    try:
        for step, batch in enumerate(loader, 1):
            scalar = batch["scalar"].to(device, non_blocking=True)
            lidars = {
                "source": batch["lidar"].to(device, non_blocking=True),
                "target": batch["lidar_teacher"].to(device, non_blocking=True),
            }
            command = batch.get("command")
            if command is None:
                command = batch.get("tfpp_command")
            if command is None:
                raise KeyError("dataset batch has neither 'command' nor 'tfpp_command'")
            command = command.to(device, non_blocking=True)
            cameras = {
                "source": batch["camera"].to(device, non_blocking=True),
                "target": batch["camera_teacher"].to(device, non_blocking=True),
            }
            values: dict[str, dict[str, np.ndarray]] = {}
            for view, camera in cameras.items():
                inputs = prepare_transfuserpp_inputs(
                    scalar=scalar, camera=camera, lidar=lidars[view], cameras=["front"],
                    config=config, command_mode="target_angle", tfpp_camera="front",
                    command_override=command,
                )
                captured.clear()
                with torch.no_grad():
                    outputs = net(**inputs)
                checkpoint = outputs[2]
                speed_logits = outputs[1]
                if checkpoint is None or speed_logits is None or "fused" not in captured:
                    raise RuntimeError("TF++ did not produce fused/checkpoint/speed outputs")
                values[view] = {
                    "fused": captured["fused"].detach().cpu().numpy(),
                    "checkpoint": checkpoint.detach().cpu().numpy(),
                    "speed_logits": speed_logits.detach().cpu().numpy(),
                    "target_point": inputs["target_point"].detach().cpu().numpy(),
                    "ego_vel": inputs["ego_vel"].detach().cpu().numpy(),
                    "command": inputs["command"].detach().cpu().numpy(),
                }
            batch_size = int(batch["index"].shape[0])
            if not stores["source"]:
                shapes: dict[str, list[int]] = {}
                for name, array in values["source"].items():
                    shape = tuple(int(value) for value in array.shape[1:])
                    shapes[name] = list(shape)
                    for view in roots:
                        stores[view][name] = np.lib.format.open_memmap(
                            roots[view] / f"{name}.npy", mode="w+", dtype=dtype,
                            shape=(len(dataset), *shape),
                        )
                for view, root in roots.items():
                    _write_metadata(root, {**common, "view": view, "shapes": shapes})
            end = cursor + batch_size
            for view in roots:
                for name, store in stores[view].items():
                    store[cursor:end] = values[view][name].astype(dtype, copy=False)
                index_stores[view]["index"][cursor:end] = batch["index"].numpy()
                index_stores[view]["episode"][cursor:end] = batch["episode_idx"].numpy()
                index_stores[view]["frame"][cursor:end] = batch["frame_idx"].numpy()
            cursor = end
            if step == 1 or step % args.log_every == 0:
                elapsed = max(time.time() - start, 1e-6)
                print(
                    f"ensemble_cache checkpoint={Path(args.checkpoint).name} "
                    f"batch={step:04d}/{len(loader):04d} samples={cursor} "
                    f"samples/s={cursor/elapsed:.1f}", flush=True,
                )
    finally:
        handle.remove()
    if cursor != len(dataset):
        raise RuntimeError(f"wrote {cursor} samples, expected {len(dataset)}")
    print(json.dumps({"output_root": str(output), "samples": cursor,
                      "elapsed_sec": time.time()-start}, indent=2), flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Cache checkpoint-specific paired TF++ fused/policy outputs.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pdm-dual-root", default="")
    source.add_argument("--paired-root", default="")
    source.add_argument("--index", default="")
    parser.add_argument("--episode-root-override", default="")
    parser.add_argument("--teacher-view-root", default="")
    parser.add_argument("--teacher-view-dirname", default="rgb_canonical")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--garage-root", required=True)
    parser.add_argument("--team-config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--source-profile", default="tfpp_calib_pair_target")
    parser.add_argument("--target-profile", default="tfpp_calib_pair_target")
    parser.add_argument("--source-camera", default="shifted")
    parser.add_argument("--target-camera", default="front")
    parser.add_argument("--source-image-dir", default="rgb")
    parser.add_argument("--target-image-dir", default="rgb_canonical")
    parser.add_argument("--source-lidar-dir", default="lidar_shifted")
    parser.add_argument("--target-lidar-dir", default="lidar")
    parser.add_argument("--image-size", type=int, nargs=2, default=[1024, 512])
    parser.add_argument("--lidar-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--dtype", choices=("float16", "float32"), default="float16")
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--cpu", action="store_true")
    return parser


def main() -> None:
    cache(build_arg_parser().parse_args())


if __name__ == "__main__":
    main()
