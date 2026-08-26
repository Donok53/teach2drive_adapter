# Checkpoint-specific SE(3) adaptation under a Tesla vehicle and sensor shift

Date: 2026-08-26
Status: validated on the local 20-mission seed-0 protocol

## Result in one sentence

Three checkpoint-specific SE(3) adapters let the released TF++ ensemble drive
the Tesla Model 3 with a shifted front camera and canonicalized roof LiDAR at a
level close to the native Lincoln/canonical reference on the same local
20-mission suite.

This is evidence of **system-level robustness under the joint vehicle and
sensor change**. It is not yet proof that the adapter learned vehicle dynamics:
the trainable module receives camera calibration geometry, while the Tesla
vehicle difference is handled implicitly by the unchanged TF++ planner and
controller. A matched Tesla shifted-sensor run without the adapter and multiple
evaluation seeds are still needed for a causal vehicle-adaptation claim.

## Evaluated system

```text
Tesla Model 3 ego
  + front RGB at [x=1.25, y=0, z=1.95, roll=0, pitch=0, yaw=0]
  + canonicalized roof LiDAR at [x=0, y=0, z=2.5, yaw=-90]
  + released TF++ all_towns ensemble
      model_0030_1.pth
      model_0030_0.pth
      model_0030_2.pth
  + one checkpoint-specific SE(3) adapter per TF++ model
  + original TF++ decoder and controller
```

There is no learned vehicle-response module, safety override, adapter gate, or
ensemble blend in this result. The three adapters are always on and are loaded
in the pinned checkpoint order shown above.

## Paired teacher/student training

The 3-hour Tesla paired dataset contains the same timestamp, scene, LiDAR,
navigation target, speed, and command for both views.

- Teacher: the frozen TF++ checkpoint receives `rgb_canonical` from the
  canonical front-camera pose `[-1.5, 0, 2.0, 0, 0, 0]`.
- Student: the same frozen checkpoint receives RGB from the shifted pose
  `[1.25, 0, 1.95, 0, 0, 0]`.
- Only the small SE(3) adapter is optimized. TF++ remains frozen.
- Each released ensemble checkpoint has its own cache and its own adapter.
- Split: 33,116 train samples and 5,853 validation samples, separated by
  episode; seed 2026.

The adapter is inserted after the four-stage RGB/LiDAR backbone fusion and
before the released TF++ transformer decoder:

```text
shifted fused feature F: [1512, 8, 8]
  ├─ 1x1 feature projection: 1512 -> 64 ─┐
  └─ SE(3) geometry G: [10, 8, 8]        │ add -> CNN -> 1x1: 64 -> 1512 -> R
       └─ 1x1 geometry projection: 10 -> 64 ─┘

adapted fused feature = F + R
```

`G` contains, per 8x8 token, three camera-origin deltas, three ray-direction
deltas, three Pluecker-moment deltas, and one log focal-length ratio. The last
projection that produces `R` is zero-initialized, so the untrained adapter is
an exact identity mapping.

The residual is not a second copy of `F`. It is a learned nonlinear correction
`R = h(P_f(F) + P_g(G))`; the skip connection preserves the original feature
while allowing the correction to be positive or negative in every channel.

## Training objective

For each paired sample, the frozen teacher produces canonical fused features,
10 path checkpoints, and a target-speed distribution. The student produces the
same outputs after its adapter. The optimized loss is:

```text
L = 1.0 * smooth_L1(adapted_feature, teacher_feature)
  + 0.1 * cosine_loss(adapted_feature, teacher_feature)
  + 0.5 * smooth_L1(student_checkpoints, teacher_checkpoints)
  + 0.2 * KL(student_speed_distribution, teacher_speed_distribution)
  + 0.001 * mean_abs(adapter_residual)
```

The subtraction/comparison with the target therefore occurs inside these loss
functions during training. At evaluation time there is no teacher and no loss;
only `F + R` is forwarded to the frozen decoder.

Validation at the selected checkpoint:

| TF++ checkpoint | Best epoch | Checkpoint L1, base -> adapted | Reduction | Speed KL, base -> adapted | Reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| `model_0030_1` | 12 | 0.31785 -> 0.07727 | 75.7% | 0.51475 -> 0.11368 | 77.9% |
| `model_0030_0` | 7 | 0.19989 -> 0.05504 | 72.5% | 0.39029 -> 0.10536 | 73.0% |
| `model_0030_2` | 5 | 0.28192 -> 0.05171 | 81.7% | 0.21615 -> 0.06130 | 71.6% |

The policy outputs improve strongly even though raw feature L1 alone does not
(it changes by -5.7%, -2.1%, and -1.3%, respectively). This is why this run is
best described as policy-preserving calibration rather than plain feature
matching.

## Closed-loop result

The exact per-mission results are committed for both the
[`Tesla/shifted-adapter run`](results/tesla_ensemble_se3_seed0_20m.tsv) and the
[`Lincoln native reference`](results/lincoln_native_tfpp_seed0_20m.tsv).

| Setup | Vehicle | Sensors | Missions | Strict PASS | Mean route | Mean driving score |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Native TF++ reference | Lincoln MKZ | Canonical RGB + LiDAR | 20 | 14/20 | 100.000 | 94.365 |
| Tesla-trained ensemble SE(3) | Tesla Model 3 | Shifted RGB + canonicalized LiDAR | 20 | 15/20 | 100.000 | 95.203 |

`Strict PASS` is the local evaluator's `outcome` field. Mean driving score is
the mean `score_composed`. This local 20-mission suite is useful for controlled
iteration, but it is not the full official 220-route Bench2Drive evaluation.

All 20 routes reached 100% completion. Of the five strict failures, missions 0,
11, and 12 have only minimum-speed penalties (scores 84.370, 99.706, and
99.985); missions 3 and 5 have one vehicle collision each (score 60.000). The
remaining 15 missions are perfect 100-point runs. On this single seed, the
joint-shift setup is therefore one strict pass and 0.838 driving-score points
above the Lincoln native reference; that small difference should not be treated
as statistically significant without repeated seeds.

## Reproduction on DL2

Train all three adapters and automatically start the two-GPU evaluation:

```bash
cd /media/aimlab/HDD00/users/byeongjae/workspace/teach2drive/code/teach2drive_adapter
bash scripts/run_tesla_ensemble_se3_train_then_tesla_eval_dl2.sh
```

Re-run only the two-GPU evaluation from the validated adapters:

```bash
TRAIN_RUN=tesla_ensemble_spatial_se3_policy_v3_20260826 \
EVAL_BASE=eval_tesla_trained_ensemble_se3_on_tesla_20m_seed0_2gpu_v2_20260826 \
bash scripts/run_tesla_ensemble_se3_eval_2gpu_dl2.sh
```

Runtime checkpoints and cached feature arrays are intentionally excluded from
Git. Their DL2 root is:

```text
/media/aimlab/HDD00/users/byeongjae/workspace/teach2drive/data/runs/
  tesla_ensemble_spatial_se3_policy_v3_20260826/
```

Checkpoint identity:

| Model | Released TF++ SHA-256 | Adapter SHA-256 |
| --- | --- | --- |
| `model_0030_1` | `0ff5062a234f5919385957c4b46df8a10adcf09a88a427198e0e2e655b5935cb` | `1cb291ae78e459f0b0ea99fd63e0c992dc23a7c5d71bea0fe7fa2ee7dfabd4a7` |
| `model_0030_0` | `d6fbdc28f7398354beadc7cf6765d866457c957f7b470c88ba206e73311a3b44` | `62d846c63140f847e3048fd77bac6eb18365022a52a82b360b92b3a3ce74efa9` |
| `model_0030_2` | `09e04af4bc06c8b96979309a22e96263079fb5782c18897eff293fedb647bcac` | `19d9b73995bd2327c53c5aa0365d56277421300ff4378542180baf8f84302408` |

## Claim boundary and next controls

The defensible current conclusion is:

> The camera-calibration adapter preserves strong TF++ closed-loop behavior
> when both the ego vehicle and camera pose differ from the Lincoln/canonical
> reference.

The following experiments would strengthen that statement:

1. Tesla + shifted sensor + no adapter, with the same complete 20 missions.
2. Tesla + canonical sensor + no adapter, separating vehicle from sensor shift.
3. Tesla + shifted sensor + adapter across at least three seeds.
4. The full 220-route Bench2Drive evaluation for the adapted system.
