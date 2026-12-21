# GIST Server Research Snapshot — 2026-12-21

This document records the GitHub preservation of the research work that was
present in the GIST server workspaces on 2026-12-21 (KST).

## Snapshot branches

| GIST workspace | GitHub branch | Snapshot commit | Scope |
| --- | --- | --- | --- |
| Tesla/helper workspace | `gist/tesla-helper-snapshot-20261221` | `c745c34` | Tesla/Lincoln sensor, vehicle, temporal, calibration, collection, evaluation, and recovery experiments |
| Lincoln dual-sensor workspace | `gist/lincoln-dual-sensor-snapshot-20261221` | `14dee9b` | Lincoln paired camera/LiDAR collection and dual-sensor experiment variant |
| Main Teach2Drive workspace | `gist/main-workspace-snapshot-20261221` | `451c820` | Existing local commit history plus the latest LoRA, PDM-Lite, collection, canonicalizer, and evaluation changes |
| Expert-ablation workspace | `gist/expert-ablation4-snapshot-20261221` | `fa768e3` | Four-way expert ablation launch configuration and its local commit history |
| CARLA Garage overrides | `gist/carla-garage-overrides-snapshot-20261221` | `d6db3a6` | Patch against `autonomousvision/carla_garage` `leaderboard_2` at `beb3433`, plus the custom front-triplet data agent |

The branches are intentionally separate. The GIST workspaces evolved from
different base commits and contain experiment-specific versions of some files;
merging all snapshots into `main` without review would overwrite meaningful
differences.

## Included

- Adapter model and training source code.
- Camera, LiDAR, post, vehicle, temporal, LoRA, and calibration experiments.
- CARLA and Bench2Drive collection/evaluation agents.
- Experiment launch, queue, rescue, monitoring, and summarization scripts.
- Sensor-rig and training/evaluation configurations.
- Test code and research documentation.
- Small textual dataset/result summaries.
- The committed local history that existed in the GIST `main` and expert
  ablation workspaces.

## Intentionally excluded

The following runtime artifacts were not uploaded to GitHub:

- Raw or processed datasets.
- Model checkpoints and optimizer states (`*.pt`, `*.pth`, `*.ckpt`).
- Evaluation videos, route outputs, logs, and cache directories.
- Python bytecode and `__pycache__` directories.
- Timestamped `.bak`, `.orig`, `.before_*`, and `.pre_*` safety copies.
- Base64 transfer fragments and upload tests.
- Accidental shell scratch files.

These exclusions do not remove research source or experiment definitions. They
prevent generated binaries, duplicates, and machine-local scratch data from
polluting Git history.

## Validation performed

- Every changed/new Python source selected for the snapshots passed
  `python3 -m py_compile`.
- Every changed/new shell script selected for the snapshots passed `bash -n`.
- The CARLA Garage patch passed a reverse `git apply --check` against the GIST
  working tree from which it was generated.
- GitHub remote refs were queried after each push and matched the commit hashes
  listed above.
- No private key, GitHub token, or cloud access key was found in the uploaded
  changes.

## Inspect or restore a snapshot

Fetch all GIST preservation branches:

```bash
git fetch origin 'refs/heads/gist/*:refs/remotes/origin/gist/*'
```

Create a local branch for one snapshot, for example:

```bash
git switch --create gist-tesla-helper \
  --track origin/gist/tesla-helper-snapshot-20261221
```

Compare a snapshot with the current `main` branch:

```bash
git diff main...origin/gist/tesla-helper-snapshot-20261221
```

Do not merge a full snapshot directly into `main`. Select the validated files
or commits required for the next experiment and cherry-pick or merge them in a
review branch.

## CARLA Garage overrides

The upstream CARLA Garage repository is not owned by the project account, so
its GIST changes are stored in the Teach2Drive snapshot branch instead of being
pushed to upstream. On branch
`gist/carla-garage-overrides-snapshot-20261221`, see:

```text
vendor_patches/carla_garage/README.md
vendor_patches/carla_garage/gist-working-tree-20261221.patch
vendor_patches/carla_garage/custom_files/team_code/data_agent_front_triplet_shifted.py
```

Apply the tracked patch from the root of a compatible CARLA Garage checkout:

```bash
git apply /path/to/gist-working-tree-20261221.patch
```
