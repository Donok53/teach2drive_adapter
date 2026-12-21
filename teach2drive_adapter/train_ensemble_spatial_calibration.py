from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .train_spatial_calibration_adapter import SpatialCalibrationAdapter, _parse_pose
from .train_transfuserpp_feature_then_fusion_adapter import _split_by_episode
from .transfuserpp_bridge import load_transfuserpp


class PolicyCalibrationCache:
    names = ("fused", "checkpoint", "speed_logits", "target_point", "ego_vel", "command")

    def __init__(self, root: str) -> None:
        self.root = Path(root).expanduser()
        self.metadata = json.loads((self.root / "metadata.json").read_text(encoding="utf-8"))
        self.arrays = {name: np.load(self.root / f"{name}.npy", mmap_mode="r") for name in self.names}
        self.episode = np.load(self.root / "sample_episode.npy", mmap_mode="r")
        self.frame = np.load(self.root / "sample_frame.npy", mmap_mode="r")


class PolicyCalibrationDataset(Dataset):
    def __init__(self, source: PolicyCalibrationCache, target: PolicyCalibrationCache, indices: np.ndarray):
        if not np.array_equal(source.episode, target.episode) or not np.array_equal(source.frame, target.frame):
            raise ValueError("source/target policy caches are not aligned")
        self.source, self.target = source, target
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self) -> int:
        return int(len(self.indices))

    def __getitem__(self, item: int):
        index = int(self.indices[item])
        return {
            "source_fused": torch.from_numpy(np.array(self.source.arrays["fused"][index], copy=True)),
            "target_fused": torch.from_numpy(np.array(self.target.arrays["fused"][index], copy=True)),
            "source_checkpoint": torch.from_numpy(np.array(self.source.arrays["checkpoint"][index], copy=True)),
            "target_checkpoint": torch.from_numpy(np.array(self.target.arrays["checkpoint"][index], copy=True)),
            "source_speed": torch.from_numpy(np.array(self.source.arrays["speed_logits"][index], copy=True)),
            "target_speed": torch.from_numpy(np.array(self.target.arrays["speed_logits"][index], copy=True)),
            "target_point": torch.from_numpy(np.array(self.source.arrays["target_point"][index], copy=True)),
            "ego_vel": torch.from_numpy(np.array(self.source.arrays["ego_vel"][index], copy=True)),
            "command": torch.from_numpy(np.array(self.source.arrays["command"][index], copy=True)),
        }


def planner_from_fused(net, config, fused, target_point, ego_vel, command):
    """Run the frozen released TF++ controller-input head from backbone fused features."""
    batch = int(fused.shape[0])
    if bool(config.two_tp_input):
        raise ValueError("two_tp_input is not supported by the calibration cache")
    if not bool(config.transformer_decoder_join):
        raise ValueError("this trainer expects the released transformer_decoder_join TF++ head")
    fused = net.change_channel(fused)
    fused = fused + net.encoder_pos_encoding(fused)
    fused = torch.flatten(fused, start_dim=2)
    if net.extra_sensors:
        extra = []
        if bool(config.use_velocity):
            extra.append(net.velocity_normalization(ego_vel))
        if bool(config.use_discrete_command):
            extra.append(command)
        extra = net.extra_sensor_encoder(torch.cat(extra, dim=1))
        extra = extra + net.extra_sensor_pos_embed.repeat(batch, 1)
        fused = torch.cat((fused, extra.unsqueeze(2)), dim=2)
    fused = torch.permute(fused, (0, 2, 1))
    if bool(config.tp_attention):
        tp_token = net.tp_encoder(target_point) + net.tp_pos_embed
        fused = torch.cat((fused, tp_token.unsqueeze(1)), dim=1)
        joined, _attention = net.join(net.checkpoint_query.repeat(batch, 1, 1), fused)
    else:
        joined = net.join(net.checkpoint_query.repeat(batch, 1, 1), fused)
    gru_features = joined[:, : config.predict_checkpoint_len]
    target_speed_features = joined[:, config.predict_checkpoint_len]
    checkpoint = net.checkpoint_decoder(gru_features, target_point)
    if bool(config.input_path_to_target_speed_network):
        speed_input = torch.cat(
            (target_speed_features, checkpoint.reshape(batch, config.predict_checkpoint_len * 2)), dim=1
        )
        speed_logits = net.target_speed_network(speed_input)
    else:
        speed_logits = net.target_speed_network(target_speed_features)
    return checkpoint, speed_logits


def _run_epoch(model, net, config, loader, optimizer, device, args, train: bool, epoch: int):
    model.train(train)
    totals = {name: 0.0 for name in (
        "loss", "feature", "cosine", "checkpoint", "speed", "residual",
        "input_feature_l1", "adapted_feature_l1", "base_checkpoint_l1",
        "adapted_checkpoint_l1", "base_speed_kl", "adapted_speed_kl",
    )}
    totals["samples"] = 0
    phase = "train" if train else "val"
    for step, batch in enumerate(loader, 1):
        batch = {name: value.to(device, non_blocking=True).float() for name, value in batch.items()}
        source_fused, target_fused = batch["source_fused"], batch["target_fused"]
        with torch.set_grad_enabled(train):
            adapted_fused = model.adapt("fused", source_fused)
            checkpoint, speed_logits = planner_from_fused(
                net, config, adapted_fused, batch["target_point"], batch["ego_vel"], batch["command"]
            )
            feature_loss = F.smooth_l1_loss(adapted_fused, target_fused)
            cosine_loss = 1.0 - F.cosine_similarity(
                adapted_fused.mean((2, 3)), target_fused.mean((2, 3)), dim=1
            ).mean()
            checkpoint_loss = F.smooth_l1_loss(checkpoint, batch["target_checkpoint"])
            speed_loss = F.kl_div(
                F.log_softmax(speed_logits, dim=1),
                F.softmax(batch["target_speed"], dim=1), reduction="batchmean",
            )
            residual_loss = torch.mean(torch.abs(adapted_fused - source_fused))
            loss = (
                float(args.feature_weight) * feature_loss
                + float(args.cosine_weight) * cosine_loss
                + float(args.checkpoint_weight) * checkpoint_loss
                + float(args.speed_weight) * speed_loss
                + float(args.residual_weight) * residual_loss
            )
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
                optimizer.step()
        with torch.no_grad():
            input_feature_l1 = torch.mean(torch.abs(source_fused - target_fused))
            adapted_feature_l1 = torch.mean(torch.abs(adapted_fused - target_fused))
            base_checkpoint_l1 = torch.mean(torch.abs(batch["source_checkpoint"] - batch["target_checkpoint"]))
            adapted_checkpoint_l1 = torch.mean(torch.abs(checkpoint - batch["target_checkpoint"]))
            target_probs = F.softmax(batch["target_speed"], dim=1)
            base_speed_kl = F.kl_div(F.log_softmax(batch["source_speed"], dim=1), target_probs, reduction="batchmean")
            adapted_speed_kl = F.kl_div(F.log_softmax(speed_logits, dim=1), target_probs, reduction="batchmean")
        values = {
            "loss": loss, "feature": feature_loss, "cosine": cosine_loss,
            "checkpoint": checkpoint_loss, "speed": speed_loss, "residual": residual_loss,
            "input_feature_l1": input_feature_l1, "adapted_feature_l1": adapted_feature_l1,
            "base_checkpoint_l1": base_checkpoint_l1, "adapted_checkpoint_l1": adapted_checkpoint_l1,
            "base_speed_kl": base_speed_kl, "adapted_speed_kl": adapted_speed_kl,
        }
        batch_size = int(source_fused.shape[0])
        for name, value in values.items(): totals[name] += float(value.detach()) * batch_size
        totals["samples"] += batch_size
        if step % int(args.log_every_batches) == 0 or step == len(loader):
            count = max(totals["samples"], 1)
            print(
                f"epoch={epoch:03d} phase={phase} batch={step:04d}/{len(loader):04d} "
                f"loss={totals['loss']/count:.6f} feature={totals['feature']/count:.6f} "
                f"checkpoint={totals['checkpoint']/count:.6f} speed={totals['speed']/count:.6f}",
                flush=True,
            )
    samples = max(totals.pop("samples"), 1)
    return {name: value / samples for name, value in totals.items()}


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    out = Path(args.out_dir).expanduser(); out.mkdir(parents=True, exist_ok=True)
    source, target = PolicyCalibrationCache(args.source_cache), PolicyCalibrationCache(args.target_cache)
    unique_episodes = np.unique(source.episode)
    if args.split_mode == "temporal" or (args.split_mode == "auto" and len(unique_episodes) < 2):
        sample_count = int(len(source.episode))
        val_count = min(max(1, int(round(sample_count * args.val_ratio))), sample_count - 1)
        split = sample_count - val_count
        train_indices = np.arange(0, split, dtype=np.int64)
        val_indices = np.arange(split, sample_count, dtype=np.int64)
    else:
        train_indices, val_indices = _split_by_episode(source.episode, args.val_ratio, args.seed)
    if len(train_indices) == 0 or len(val_indices) == 0:
        raise ValueError(
            f"empty train/validation split: train={len(train_indices)} val={len(val_indices)} "
            f"samples={len(source.episode)} episodes={len(unique_episodes)} split_mode={args.split_mode}"
        )
    if args.max_train_samples > 0: train_indices = train_indices[:args.max_train_samples]
    if args.max_val_samples > 0: val_indices = val_indices[:args.max_val_samples]
    loaders = {
        "train": DataLoader(PolicyCalibrationDataset(source,target,train_indices), batch_size=args.batch_size,
                            shuffle=True,num_workers=args.num_workers,pin_memory=True,persistent_workers=args.num_workers>0),
        "val": DataLoader(PolicyCalibrationDataset(source,target,val_indices), batch_size=args.batch_size,
                          shuffle=False,num_workers=args.num_workers,pin_memory=True,persistent_workers=args.num_workers>0),
    }
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    net, config, load_info = load_transfuserpp(
        args.garage_root, args.team_config, device=device, checkpoint=args.checkpoint
    )
    net.eval()
    for parameter in net.parameters(): parameter.requires_grad_(False)
    # cuDNN's GRU backward is disabled in eval mode even when only gradients
    # with respect to its input are required.  The decoder weights stay frozen;
    # train mode merely keeps the differentiable GRU execution path enabled.
    net.checkpoint_decoder.train()
    fused_shape = tuple(int(value) for value in source.arrays["fused"].shape[1:])
    model = SpatialCalibrationAdapter(
        {"fused": fused_shape}, args.actual_pose, args.canonical_pose,
        actual_fov=args.actual_fov, canonical_fov=args.canonical_fov,
        hidden_channels=args.hidden_channels,
        actual_lidar_pose=args.actual_lidar_pose,
        canonical_lidar_pose=args.canonical_lidar_pose,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    metadata = {
        "mode": "tfpp_checkpoint_specific_spatial_se3_policy_adapter",
        "feature_shapes": {"fused": list(fused_shape)}, "feature_names": ["fused"],
        "fused_only": True, "actual_pose": args.actual_pose, "canonical_pose": args.canonical_pose,
        "actual_fov": args.actual_fov, "canonical_fov": args.canonical_fov,
        "actual_lidar_pose": args.actual_lidar_pose,
        "canonical_lidar_pose": args.canonical_lidar_pose,
        "tfpp_checkpoint": str(Path(args.checkpoint).expanduser()), "tfpp_load_info": load_info,
        "train_samples": int(len(train_indices)), "val_samples": int(len(val_indices)), "args": vars(args),
    }
    (out/"metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    best, stale, history, start = float("inf"), 0, [], time.time()
    for epoch in range(1,args.epochs+1):
        train_metrics = _run_epoch(model,net,config,loaders["train"],optimizer,device,args,True,epoch)
        with torch.no_grad():
            val_metrics = _run_epoch(model,net,config,loaders["val"],None,device,args,False,epoch)
        feature_recovery=1-val_metrics["adapted_feature_l1"]/max(val_metrics["input_feature_l1"],1e-12)
        checkpoint_recovery=1-val_metrics["adapted_checkpoint_l1"]/max(val_metrics["base_checkpoint_l1"],1e-12)
        speed_recovery=1-val_metrics["adapted_speed_kl"]/max(val_metrics["base_speed_kl"],1e-12)
        if args.selection_metric == "loss":
            selection_value = val_metrics["loss"]
        else:
            checkpoint_ratio = val_metrics["adapted_checkpoint_l1"] / max(
                val_metrics["base_checkpoint_l1"], 1e-12
            )
            speed_ratio = val_metrics["adapted_speed_kl"] / max(
                val_metrics["base_speed_kl"], 1e-12
            )
            selection_value = (
                float(args.selection_checkpoint_weight) * checkpoint_ratio
                + float(args.selection_speed_weight) * speed_ratio
            ) / max(
                float(args.selection_checkpoint_weight) + float(args.selection_speed_weight),
                1e-12,
            )
        history.append({
            "epoch": epoch,
            "train": train_metrics,
            "val": val_metrics,
            "selection_metric": args.selection_metric,
            "selection_value": selection_value,
        })
        (out/"history.json").write_text(json.dumps(history,indent=2),encoding="utf-8")
        print(f"epoch={epoch:03d} train={train_metrics['loss']:.6f} val={val_metrics['loss']:.6f} "
              f"feature_recovery={feature_recovery:.3f} checkpoint_recovery={checkpoint_recovery:.3f} "
              f"speed_recovery={speed_recovery:.3f} selection={selection_value:.6f}",flush=True)
        if selection_value < best-args.early_stop_min_delta:
            best,stale=selection_value,0
            torch.save({
                "model_state":model.state_dict(),"metadata":metadata,"epoch":epoch,
                "val":val_metrics,"selection_metric":args.selection_metric,
                "selection_value":selection_value,
            },out/"best_model.pt")
        else:
            stale+=1
            if stale>=args.early_stop_patience:
                print(f"early_stop epoch={epoch} best={best:.6f}",flush=True); break
    print(json.dumps({"best_selection":best,"selection_metric":args.selection_metric,
                      "epochs":len(history),"elapsed_sec":time.time()-start},indent=2),flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
    p=argparse.ArgumentParser(description="Train a checkpoint-specific always-on SE(3) adapter with policy consistency.")
    p.add_argument("--source-cache",required=True); p.add_argument("--target-cache",required=True)
    p.add_argument("--out-dir",required=True); p.add_argument("--garage-root",required=True)
    p.add_argument("--team-config",required=True); p.add_argument("--checkpoint",required=True)
    p.add_argument("--actual-pose",type=_parse_pose,default=_parse_pose("1.25,0,1.95,0,0,0"))
    p.add_argument("--canonical-pose",type=_parse_pose,default=_parse_pose("-1.5,0,2.0,0,0,0"))
    p.add_argument("--actual-fov",type=float,default=110.0); p.add_argument("--canonical-fov",type=float,default=110.0)
    p.add_argument("--actual-lidar-pose",type=_parse_pose,default=None)
    p.add_argument("--canonical-lidar-pose",type=_parse_pose,default=None)
    p.add_argument("--hidden-channels",type=int,default=64); p.add_argument("--feature-weight",type=float,default=1.0)
    p.add_argument("--cosine-weight",type=float,default=0.1); p.add_argument("--checkpoint-weight",type=float,default=0.5)
    p.add_argument("--speed-weight",type=float,default=0.2); p.add_argument("--residual-weight",type=float,default=0.001)
    p.add_argument("--lr",type=float,default=2e-4); p.add_argument("--weight-decay",type=float,default=1e-4)
    p.add_argument("--batch-size",type=int,default=16); p.add_argument("--num-workers",type=int,default=4)
    p.add_argument("--epochs",type=int,default=15); p.add_argument("--early-stop-patience",type=int,default=3)
    p.add_argument("--early-stop-min-delta",type=float,default=1e-6); p.add_argument("--grad-clip",type=float,default=5.0)
    p.add_argument("--val-ratio",type=float,default=0.15); p.add_argument("--seed",type=int,default=2026)
    p.add_argument("--split-mode",choices=("auto","episode","temporal"),default="auto")
    p.add_argument("--max-train-samples",type=int,default=0); p.add_argument("--max-val-samples",type=int,default=0)
    p.add_argument("--log-every-batches",type=int,default=100); p.add_argument("--cpu",action="store_true")
    p.add_argument("--selection-metric",choices=("loss","policy_balanced"),default="loss")
    p.add_argument("--selection-checkpoint-weight",type=float,default=1.0)
    p.add_argument("--selection-speed-weight",type=float,default=1.0)
    return p


def main(): train(build_arg_parser().parse_args())
if __name__=="__main__": main()
