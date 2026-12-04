# Cup Stacking from evaluation feedback

Kan Tippayamontri · m1461023 · individual Entry Level project

The local branch is `entry/cup-stacking`. The experiment uses course commit `c167fd01ba2182773e3c1ebc9c0231b60b691536`, Isaac Lab `4df6560e187f2cc66685b41b21b259f4485d0c22`, Isaac Sim 5.1.0 and LeRobot 0.4.4. The public evaluation file is `eval/cup_stacking_eval.py`, SHA-256 `5e9afa822474f600885af7c8a79fa6d0b5988bf34450e8aca6e582d06f6b83cf`.

## Current workstation restart point

The NVIDIA 580.196.07 driver rendered the original demonstrations and both public evaluations. At 17:04 on December 4, the kernel logged a GPU System Processor timeout (Xid 119), followed by Xid 154 and a required GPU reset. Both CUDA and Vulkan then failed to start new work. The desktop shares the RTX 4090. The driver is installed and the owner can reboot after saving open work. The diagnostic is in `outputs/setup/gpu-driver580-timeout.log`.

The original dataset, both trained ACT checkpoints and all 48 original-policy evaluations are complete. The broader dataset has a verified first part of 21 saved demonstrations from 33 completed attempts. Each camera decodes all 12,495 frames. One additional batch of three environments was interrupted. The first part and its log are in `datasets/m1461023/cup-broader-first` and `outputs/logs/collect-broader-first.log`. A byte-checked backup is in `outputs/collection-parts/seed1702`. The continuation initially failed during renderer startup, before creating a dataset.

The six-page workstation report at `../report-progress.pdf` contains the two measured baseline policy results and the first broader coverage check. The experiment code used for the restart is revision `8be47554c89eeec62c827207b690f9e125ae8d9a`. To rebuild the progress version from the saved evidence, run the following from the repository root.

```bash
outputs/report-tools/bin/python -c 'from pathlib import Path; import typst; typst.compile("experiments/final_report.typ", root=str(Path.cwd()), sys_inputs={"progress":"true"}, output="../report-progress.pdf")'
```

After the reboot, run these commands from the repository root, in order. The broader collector validates the saved first part, records 15 new attempts at seed 1703 and merges both parts through LeRobot. A fresh checkout records the first 33 at seed 1702. Running stages sequentially limits concurrent GPU load.

```bash
nvidia-smi --query-gpu=name,driver_version,pstate --format=csv,noheader
bash experiments/run.sh broader collect
bash experiments/run.sh broader verify
bash experiments/run.sh broader view
bash experiments/run.sh broader train
bash experiments/run.sh broader rollout
bash experiments/run.sh broader compare
bash experiments/run.sh broader train 10000
bash experiments/run.sh broader rollout 10000
bash experiments/run.sh broader compare 10000
```

## Reproduce and inspect the experiment

The original collection uses the supplied state machine, seed 1701, three environments and 48 attempts. The broader environment changes the cup-start regions and retains the controller, 11 cm separation, camera poses, lighting and language distribution. Each course verification grid requires two saved starts in each of four cells per cup. `my_specs/object_pose.ttl` defines the public centimetre-scale bounds. Earlier camera-free diagnostics are in `experiments/pilot/`.

For a fresh original run, use `bash experiments/run.sh baseline all` followed by `bash experiments/run.sh baseline all 10000`. On this workstation those stages have already completed. The runner protects existing datasets and training outputs. Check a stopped stage against its log before continuing. The 10,000-update training resumes the 2,000-update checkpoint, including the optimizer state.

| Evidence | Location |
| --- | --- |
| Recorded LeRobot datasets, both 640 × 480 RGB streams and robot states | `datasets/m1461023/` |
| Dataset checks, measured cup deltas and viewer recording | `outputs/evidence/<dataset>/verify.json`, `demo-quality.csv`, `viewer.png` and `.rrd` |
| Official object-pose heatmaps | `stores/cup-<dataset>/figures/` |
| Training configuration, weights and optimizer state | `outputs/train/<run>/checkpoints/` |
| Public rollouts, actual frames and coverage comparisons | `outputs/evidence/<run>/rollout.jsonl`, `snapshots/`, `compare.json` |
| Logs and local artifact revisions | `outputs/logs/`, `outputs/revisions/` |

Both original checkpoints scored 0/24 at seed 42, including 0/4 inside the original pose coverage and 0/20 beyond it. The original collection met 5/8 cell requirements. The first broader part meets 6/8, with 21/21 demonstrations reaching the strict goal and 20/21 ending there. The ACT loss fell from 0.696 at update 25 to 0.086 at 2,000 and 0.045 at 10,000. The camera-free pilots and the collected demonstrations are separate measurements from the learned-policy results.

The general and simulator environments are separate, with local system-library paths in `outputs/setup/general-env.sh` and `outputs/setup/native-env.sh`. With all four policies evaluated, build the figures and record artifact revisions from the repository root.

```bash
source outputs/setup/general-env.sh
python experiments/report_figures.py
python experiments/snapshot_artifacts.py
outputs/report-tools/bin/python -c 'from pathlib import Path; import typst; typst.compile("experiments/final_report.typ", root=str(Path.cwd()), output="../report.pdf")'
```

After adding the observed broader rollout findings and completing the report, package the PDF from the repository root.

```bash
python -c 'from zipfile import ZIP_DEFLATED, ZipFile; z = ZipFile("../m1461023_cp.zip", "w", ZIP_DEFLATED); z.write("../report.pdf", "report.pdf"); z.close()'
```

The assignment package uses the individual student ID and contains `report.pdf` at its root. Public GitHub and Hugging Face resources require a later publication step. The local outputs include camera footage, checkpoints and evaluation evidence for that step.
