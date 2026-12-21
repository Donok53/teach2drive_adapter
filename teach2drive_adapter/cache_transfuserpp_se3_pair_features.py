from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .cache_transfuserpp_feature_fusion_features import FUSED_FEATURE_NAME, STAGE_FEATURE_NAMES, _capture_backbone_feature_fusion_features
from .data import Teach2DriveIndexDataset, _load_image, _load_lidar, _tfpp_command_one_hot
from .tfpp_preprocessing import lidar_to_tfpp_histogram
from .transfuserpp_bridge import load_transfuserpp, prepare_transfuserpp_inputs


def _write_metadata(root: Path, payload: dict) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "metadata.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


class PairedProfileDataset(Dataset):
    """Load two calibrated camera profiles captured at the same CARLA tick."""

    def __init__(
        self,
        root: str,
        source_profile: str,
        target_profile: str,
        source_camera: str,
        target_camera: str,
        image_size: tuple[int, int],
        lidar_size: int,
        max_samples: int = 0,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.source_profile = str(source_profile)
        self.target_profile = str(target_profile)
        self.source_camera = str(source_camera)
        self.target_camera = str(target_camera)
        self.image_size = tuple(int(value) for value in image_size)
        self.lidar_size = int(lidar_size)
        self.samples: list[tuple[int, int, Path, dict]] = []
        episode_dirs = sorted(path for path in self.root.glob("episode_*") if (path / "frames.jsonl").exists())
        if not episode_dirs:
            raise RuntimeError(f"no paired episodes found under {self.root}")
        for episode_idx, episode_dir in enumerate(episode_dirs):
            with (episode_dir / "frames.jsonl").open("r", encoding="utf-8") as handle:
                for frame_idx, line in enumerate(handle):
                    if line.strip():
                        frame = json.loads(line)
                        profiles = frame.get("profile_tokens", {})
                        for profile, camera in (
                            (self.source_profile, self.source_camera),
                            (self.target_profile, self.target_camera),
                        ):
                            if profile not in profiles:
                                raise KeyError(f"missing profile_tokens[{profile!r}] in {episode_dir}/frames.jsonl:{frame_idx + 1}")
                            if camera not in profiles[profile].get("camera_tokens", {}):
                                raise KeyError(
                                    f"missing camera {camera!r} for {profile!r} "
                                    f"in {episode_dir}/frames.jsonl:{frame_idx + 1}"
                                )
                        self.samples.append((episode_idx, frame_idx, episode_dir, frame))
                        if max_samples > 0 and len(self.samples) >= int(max_samples):
                            return

    def __len__(self) -> int:
        return len(self.samples)

    @staticmethod
    def _measurement(episode_dir: Path, frame: dict) -> dict:
        token = frame.get("measurement_token")
        if not token:
            return {}
        path = episode_dir / token
        if not path.exists():
            return {}
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return json.load(handle)

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        episode_idx, frame_idx, episode_dir, frame = self.samples[int(item)]
        profiles = frame["profile_tokens"]
        source = profiles[self.source_profile]
        target = profiles[self.target_profile]
        source_image = _load_image(
            episode_dir / source["camera_tokens"][self.source_camera],
            self.image_size,
            allow_resize=False,
        )
        target_image = _load_image(
            episode_dir / target["camera_tokens"][self.target_camera],
            self.image_size,
            allow_resize=False,
        )
        source_lidar = source.get("lidar_bev_token")
        if not source_lidar:
            raise KeyError(f"missing lidar_bev_token for {self.source_profile!r} at frame {frame_idx}")
        target_lidar = target.get("lidar_bev_token")
        if not target_lidar:
            raise KeyError(f"missing lidar_bev_token for {self.target_profile!r} at frame {frame_idx}")
        lidar = _load_lidar(episode_dir / source_lidar, self.lidar_size, allow_resize=False)
        lidar_teacher = _load_lidar(
            episode_dir / target_lidar, self.lidar_size, allow_resize=False
        )
        measurement = self._measurement(episode_dir, frame)
        scalar = np.zeros(20, dtype=np.float32)
        scalar[0] = float(measurement.get("speed", frame.get("odom", {}).get("v_forward", 0.0)))
        target_point = measurement.get("target_point", (0.0, 0.0))
        if isinstance(target_point, (list, tuple)) and len(target_point) >= 2:
            scalar[10:12] = np.asarray(target_point[:2], dtype=np.float32)
        command = np.asarray(measurement.get("command_one_hot", []), dtype=np.float32).reshape(-1)
        if command.size != 6:
            command = np.zeros(6, dtype=np.float32)
            command_id = int(measurement.get("command", 4) or 4) - 1
            command[max(0, min(command_id, 5))] = 1.0
        return {
            "scalar": torch.from_numpy(scalar),
            "lidar": torch.from_numpy(lidar),
            "lidar_teacher": torch.from_numpy(lidar_teacher),
            "camera": torch.from_numpy(source_image[None]),
            "camera_teacher": torch.from_numpy(target_image[None]),
            "command": torch.from_numpy(command),
            "index": torch.tensor(item, dtype=torch.int64),
            "episode_idx": torch.tensor(episode_idx, dtype=torch.int64),
            "frame_idx": torch.tensor(frame_idx, dtype=torch.int64),
        }


def _read_laz_points(path: Path) -> np.ndarray:
    """Load the ego-frame XYZ point cloud written by CARLA Garage."""

    import laspy

    cloud = laspy.read(str(path))
    return np.stack(
        (
            np.asarray(cloud.x, dtype=np.float32),
            np.asarray(cloud.y, dtype=np.float32),
            np.asarray(cloud.z, dtype=np.float32),
        ),
        axis=1,
    )


class PdmLiteDualSensorDataset(Dataset):
    """Same-tick PDM-Lite RGB/LiDAR pairs from the dual-sensor collection.

    The source view is the deployment rig (shifted RGB and shifted LiDAR) and
    the target view is TF++'s canonical rig.  Both physical LiDAR streams are
    converted independently with the exact released TF++ histogram contract;
    no analytic BEV translation or reuse of the canonical cloud is allowed.
    """

    def __init__(
        self,
        root: str,
        source_camera_dir: str,
        target_camera_dir: str,
        source_lidar_dir: str,
        target_lidar_dir: str,
        image_size: tuple[int, int],
        lidar_size: int,
        max_samples: int = 0,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.source_camera_dir = str(source_camera_dir)
        self.target_camera_dir = str(target_camera_dir)
        self.source_lidar_dir = str(source_lidar_dir)
        self.target_lidar_dir = str(target_lidar_dir)
        self.image_size = tuple(int(value) for value in image_size)
        self.lidar_size = int(lidar_size)
        if self.lidar_size != 256:
            raise ValueError(
                "PDM-Lite dual-sensor caching requires the exact TF++ 256x256 LiDAR grid"
            )
        if not self.root.is_dir():
            raise FileNotFoundError(f"dual-sensor data root does not exist: {self.root}")

        self.samples: list[tuple[int, int, Path, str]] = []
        route_dirs = sorted(path for path in self.root.iterdir() if path.is_dir())
        if not route_dirs:
            raise RuntimeError(f"no PDM-Lite route directories found under {self.root}")
        required_dirs = (
            "measurements",
            self.source_camera_dir,
            self.target_camera_dir,
            self.source_lidar_dir,
            self.target_lidar_dir,
        )
        for episode_idx, route_dir in enumerate(route_dirs):
            missing = [name for name in required_dirs if not (route_dir / name).is_dir()]
            if missing:
                raise RuntimeError(f"{route_dir}: missing required streams {missing}")
            stream_stems = {
                "measurements": {
                    path.name[: -len(".json.gz")]
                    for path in (route_dir / "measurements").glob("*.json.gz")
                },
                self.source_camera_dir: {
                    path.stem for path in (route_dir / self.source_camera_dir).glob("*.jpg")
                },
                self.target_camera_dir: {
                    path.stem for path in (route_dir / self.target_camera_dir).glob("*.jpg")
                },
                self.source_lidar_dir: {
                    path.stem for path in (route_dir / self.source_lidar_dir).glob("*.laz")
                },
                self.target_lidar_dir: {
                    path.stem for path in (route_dir / self.target_lidar_dir).glob("*.laz")
                },
            }
            counts = {name: len(stems) for name, stems in stream_stems.items()}
            reference = stream_stems["measurements"]
            if not reference or any(stems != reference for stems in stream_stems.values()):
                raise RuntimeError(
                    f"{route_dir}: unaligned dual-sensor streams counts={counts}; "
                    "refusing to train on an intersection"
                )
            for frame_idx, stem in enumerate(sorted(reference, key=lambda value: int(value))):
                self.samples.append((episode_idx, frame_idx, route_dir, stem))
                if max_samples > 0 and len(self.samples) >= int(max_samples):
                    return

    def __len__(self) -> int:
        return len(self.samples)

    @staticmethod
    def _measurement(path: Path) -> dict:
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return json.load(handle)

    def _common_sample(self, item: int) -> tuple[int, int, Path, str, np.ndarray, np.ndarray]:
        episode_idx, frame_idx, route_dir, stem = self.samples[int(item)]
        measurement = self._measurement(route_dir / "measurements" / f"{stem}.json.gz")
        scalar = np.zeros(20, dtype=np.float32)
        scalar[0] = float(measurement.get("speed", 0.0))
        target_point = measurement.get("target_point", (0.0, 0.0))
        if isinstance(target_point, (list, tuple)) and len(target_point) >= 2:
            scalar[10:12] = np.asarray(target_point[:2], dtype=np.float32)
        command = np.asarray(measurement.get("command_one_hot", []), dtype=np.float32).reshape(-1)
        if command.size != 6:
            command = _tfpp_command_one_hot(measurement.get("command", 4))
        return episode_idx, frame_idx, route_dir, stem, scalar, command

    def load_source(self, item: int) -> dict[str, torch.Tensor]:
        """Load only deployment-rig inputs for end-to-end pre-fusion training."""

        episode_idx, frame_idx, route_dir, stem, scalar, command = self._common_sample(item)
        source_image = _load_image(
            route_dir / self.source_camera_dir / f"{stem}.jpg",
            self.image_size,
            allow_resize=False,
        )
        source_lidar = lidar_to_tfpp_histogram(
            _read_laz_points(route_dir / self.source_lidar_dir / f"{stem}.laz")
        )
        return {
            "scalar": torch.from_numpy(scalar),
            "lidar": torch.from_numpy(source_lidar),
            "camera": torch.from_numpy(source_image[None]),
            "command": torch.from_numpy(command),
            "index": torch.tensor(item, dtype=torch.int64),
            "episode_idx": torch.tensor(episode_idx, dtype=torch.int64),
            "frame_idx": torch.tensor(frame_idx, dtype=torch.int64),
        }

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        source = self.load_source(item)
        _episode_idx, _frame_idx, route_dir, stem = self.samples[int(item)]
        target_image = _load_image(
            route_dir / self.target_camera_dir / f"{stem}.jpg",
            self.image_size,
            allow_resize=False,
        )
        target_lidar = lidar_to_tfpp_histogram(
            _read_laz_points(route_dir / self.target_lidar_dir / f"{stem}.laz")
        )
        source.update(
            {
                "lidar_teacher": torch.from_numpy(target_lidar),
                "camera_teacher": torch.from_numpy(target_image[None]),
            }
        )
        return source


def cache_pair(args: argparse.Namespace) -> None:
    output = Path(args.output_root).expanduser()
    source_root = output / "source"
    target_root = output / "target"
    roots = {"source": source_root, "target": target_root}
    selected_views = ("source", "target") if args.view == "both" else (args.view,)
    for view in selected_views:
        roots[view].mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    if args.paired_root:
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
        if not args.index or not args.episode_root_override or not args.teacher_view_root:
            raise ValueError("legacy cache mode requires --index, --episode-root-override, and --teacher-view-root")
        arrays = np.load(Path(args.index).expanduser(), allow_pickle=True)
        sample_count = len(arrays["sample_episode_indices"])
        count = min(int(args.max_samples), sample_count) if args.max_samples > 0 else sample_count
        indices = np.arange(count, dtype=np.int64)
        dataset = Teach2DriveIndexDataset(
            args.index,
            indices=indices,
            cameras=["front"],
            image_size=tuple(args.image_size),
            lidar_size=args.lidar_size,
            episode_root_override=args.episode_root_override,
            strict_sensor_geometry=True,
            teacher_view_root=args.teacher_view_root,
            teacher_view_dirname=args.teacher_view_dirname,
            teacher_view_camera="front",
        )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    net, config, load_info = load_transfuserpp(
        args.garage_root,
        args.team_config,
        device=device,
        checkpoint=args.checkpoint,
    )
    net.eval()
    captured, restore = _capture_backbone_feature_fusion_features(net)
    stage_names = tuple(STAGE_FEATURE_NAMES)
    feature_names = (*stage_names, FUSED_FEATURE_NAME)
    dtype = np.float16 if args.dtype == "float16" else np.float32
    common = {
        "index": str(Path(args.index).expanduser()) if args.index else None,
        "paired_root": str(Path(args.paired_root).expanduser()) if args.paired_root else None,
        "source_profile": args.source_profile if args.paired_root else None,
        "target_profile": args.target_profile if args.paired_root else None,
        "source_camera": args.source_camera if args.paired_root else None,
        "target_camera": args.target_camera if args.paired_root else None,
        "episode_root_override": args.episode_root_override,
        "teacher_view_root": args.teacher_view_root,
        "teacher_view_dirname": args.teacher_view_dirname,
        "garage_root": str(Path(args.garage_root).expanduser()),
        "team_config": str(Path(args.team_config).expanduser()),
        "checkpoint": args.checkpoint,
        "cameras": ["front"],
        "image_size": list(args.image_size),
        "lidar_size": int(args.lidar_size),
        "stage_feature_names": list(stage_names),
        "fused_feature_name": FUSED_FEATURE_NAME,
        "load_info": load_info,
        "samples": len(dataset),
    }
    for view in selected_views:
        label = "canonical_teacher" if view == "target" else view
        _write_metadata(roots[view], {**common, "view": label})
    sample_arrays = {
        view: {
            name: np.lib.format.open_memmap(roots[view] / f"sample_{name}.npy", mode="w+", dtype=np.int64, shape=(len(dataset),))
            for name in ("episode", "frame", "index")
        }
        for view in selected_views
    }
    stores: dict[str, dict[str, np.memmap]] = {view: {} for view in selected_views}
    cursor = 0
    start = time.time()
    try:
        for step, batch in enumerate(loader, 1):
            scalar = batch["scalar"].to(device, non_blocking=True)
            all_lidars = {
                "source": batch["lidar"].to(device, non_blocking=True),
                "target": batch["lidar_teacher"].to(device, non_blocking=True),
            }
            command = batch.get("command")
            if command is not None:
                command = command.to(device, non_blocking=True)
            all_cameras = {
                "source": batch["camera"].to(device, non_blocking=True),
                "target": batch["camera_teacher"].to(device, non_blocking=True),
            }
            batch_features = {}
            for view in selected_views:
                camera = all_cameras[view]
                lidar = all_lidars[view]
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
                captured.clear()
                with torch.no_grad():
                    net(**inputs)
                batch_features[view] = {name: captured[name].detach().cpu().numpy() for name in feature_names}
            batch_size = int(batch["index"].shape[0])
            if not stores[selected_views[0]]:
                for view in selected_views:
                    root = roots[view]
                    shapes = {}
                    for name in feature_names:
                        shape = tuple(int(value) for value in batch_features[view][name].shape[1:])
                        stores[view][name] = np.lib.format.open_memmap(
                            root / f"{name}.npy", mode="w+", dtype=dtype, shape=(len(dataset), *shape)
                        )
                        shapes[name] = list(shape)
                    metadata = {**common, "view": view, "feature_shapes": shapes}
                    _write_metadata(root, metadata)
            end = cursor + batch_size
            for view in stores:
                for name, store in stores[view].items():
                    store[cursor:end] = batch_features[view][name].astype(dtype, copy=False)
            values_index = batch["index"].numpy().astype(np.int64, copy=False)
            values_episode = batch["episode_idx"].numpy().astype(np.int64, copy=False)
            values_frame = batch["frame_idx"].numpy().astype(np.int64, copy=False)
            for view in selected_views:
                sample_arrays[view]["index"][cursor:end] = values_index
                sample_arrays[view]["episode"][cursor:end] = values_episode
                sample_arrays[view]["frame"][cursor:end] = values_frame
            cursor = end
            if step == 1 or step % args.log_every == 0:
                print(f"se3_pair_cache step={step}/{len(loader)} samples={cursor} samples/s={cursor/max(time.time()-start,1e-6):.1f}", flush=True)
    finally:
        restore()
    if cursor != len(dataset):
        raise RuntimeError(f"wrote {cursor} samples, expected {len(dataset)}")
    print(json.dumps({"output_root": str(output), "samples": cursor, "elapsed_sec": time.time() - start}, indent=2))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Cache paired shifted/canonical TF++ fusion inputs without image warping.")
    parser.add_argument("--paired-root", default="", help="Native paired collection containing frame.profile_tokens.")
    parser.add_argument("--source-profile", default="front_camera_shifted")
    parser.add_argument("--target-profile", default="tfpp_ego")
    parser.add_argument("--source-camera", default="front")
    parser.add_argument("--target-camera", default="front")
    parser.add_argument("--view", choices=("both", "source", "target"), default="both")
    parser.add_argument("--index", default="")
    parser.add_argument("--episode-root-override", default="")
    parser.add_argument("--teacher-view-root", default="")
    parser.add_argument("--teacher-view-dirname", default="rgb_canonical")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--garage-root", required=True)
    parser.add_argument("--team-config", required=True)
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--image-size", type=int, nargs=2, default=[1024, 512])
    parser.add_argument("--lidar-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--dtype", choices=("float16", "float32"), default="float16")
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--cpu", action="store_true")
    return parser


def main() -> None:
    cache_pair(build_arg_parser().parse_args())


if __name__ == "__main__":
    main()
