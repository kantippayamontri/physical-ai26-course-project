# Learning to stack cups from evaluation feedback

Kan Tippayamontri · m1461023 · individual Entry Level project

The course repository is pinned at `c167fd01ba2182773e3c1ebc9c0231b60b691536`, Isaac Lab at `4df6560e187f2cc66685b41b21b259f4485d0c22`, Isaac Sim at 5.1.0 and LeRobot at 0.4.4. The experiment branch is `entry/cup-stacking`. The public task file is `eval/cup_stacking_eval.py`, SHA-256 `5e9afa822474f600885af7c8a79fa6d0b5988bf34450e8aca6e582d06f6b83cf`.

The local report is `../report.pdf`. Its submission archive is `../m1461023_cp.zip`. It contains only `report.pdf` at the ZIP root. Publication and institutional submission are separate from this local implementation.

## Data and evaluation

| Collection | Completed attempts | Saved episodes | Frames per camera | Public geometry ever / final | Verified pose cells |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 48 | 37 | 22,015 | 37 / 37 | 5/8 |
| Broader | 42 | 26 | 15,470 | 26 / 25 | 6/8 |

The original seed was 1701. The broader collector completed 33 attempts at seed 1702 and nine at seed 1703. Two additional three-environment batches ended in GPU firmware timeouts, bringing the total initiated attempts to 48. Training uses only the successful saved episodes. The original broader recording parts and logs are preserved in `datasets/m1461023/cup-broader-{first,continuation}/` and `outputs/logs/collect-broader-{first,continuation}.log`. The LeRobot merge checked frame, episode and task alignment, both RGB cameras, joint states and actions at the boundaries. The original and merged datasets retain the course feature schema.

The public evaluator uses seed 42, three parallel environments and a 20-second timeout. All four ACT checkpoints encountered the same 24 starting conditions. The original dataset covers four of those starts and the broader dataset covers 12. A success resets its environment early, so a shared seed can produce different later starts across policies. Each raw rollout log records the public evaluator hash, cup positions, lighting, instruction and outcome. The earlier camera-free experiment is in `experiments/pilot/`.

| Policy | All public trials | Inside pose coverage | Beyond pose coverage |
| --- | ---: | ---: | ---: |
| Original ACT, 2,000 and 10,000 updates (each) | 0/24 | 0/4 | 0/20 |
| Broader ACT, 2,000 and 10,000 updates (each) | 0/24 | 0/12 | 0/12 |
| Original trajectory regression | 5/24 | 1/5 | 4/19 |
| Broader trajectory regression | 19/24 | 9/10 | 10/14 |

All six evaluations finished, for 144 logged trials. The two trajectory runs had three starts with identical cup positions, lighting and instructions. On those three, the original-data model timed out and the broader-data model stacked the cups each time. The report shows the matched first trial and a failed placement from the broader-data model.

The trajectory models use the two cup centroids in the wrist image and the measured seventh joint angle to predict 595 steps. Each step has seven arm joint targets and one gripper command. Training uses only demonstration images, state and actions. The leave-one-episode-out mean absolute arm errors were 0.0052 rad on the original set and 0.0109 rad on the broader set. Each training run loads its saved LeRobot checkpoint and processors and checks the opening actions. The course public score and this offline action metric are reported separately.

A second offline check tests every ACT checkpoint on eight fixed frames from every episode in the other dataset. It applies the deployed image resize and checkpoint processors, selects the first action in a fresh chunk, and measures the seven-arm-joint MAE in radians and gripper-sign accuracy. The recorded observations, actions and source dataset differ from those used to fit that policy. Results are in `outputs/evidence/act-transfer.json`.

## Reproduction

Run commands from the repository root. On this workstation the general and simulator environments have native library settings in `outputs/setup/general-env.sh` and `outputs/setup/native-env.sh`. The runner uses them when present. It protects existing datasets and training directories. Run individual stages to continue an existing experiment.

For a fresh recording, use the following with `run=baseline` and then `run=broader`. Each recorder uses the course scripted controller. The broader collector reproduces the 33 and nine completed attempts separately and merges them with LeRobot. Verification compares initial cup positions against `my_specs/object_pose.ttl`. The two-by-two grids require two accepted demonstrations per cell.

```bash
run=baseline
bash experiments/run.sh "$run" collect
bash experiments/run.sh "$run" verify
bash experiments/run.sh "$run" view
bash experiments/run.sh "$run" train
bash experiments/run.sh "$run" rollout
bash experiments/run.sh "$run" compare
```

The 10,000-update ACT run resumes the saved 2,000-update model and AdamW optimizer. `CUP_TRAIN_DEVICE=cpu` selects the CPU for training. The original used CUDA and the broader run used CPU after the graphics-driver fault. Public rollouts require the Isaac Sim renderer.

```bash
bash experiments/run.sh "$run" train 10000
bash experiments/run.sh "$run" rollout 10000
bash experiments/run.sh "$run" compare 10000

bash experiments/run.sh "$run" train trajectory
bash experiments/run.sh "$run" rollout trajectory
bash experiments/run.sh "$run" compare trajectory
```

The best public checkpoint is `outputs/train/broader-trajectory/checkpoints/last/pretrained_model/`, with evaluated model revision `cd9993144a711d4f2da3bc4afcff51d4911301b3`. The course runner removes the training-only `use_peft: false` setting on first load. The trained and evaluated revisions have identical weights and processors. The runner loads the `lerobot-cuptrajectory` implementation from `scripts/cup_trajectory.py`. To reproduce its score, run `bash experiments/run.sh broader rollout trajectory` followed by `bash experiments/run.sh broader compare trajectory`. The following course command checks how many original ACT starts are covered by the broader dataset.

```bash
source outputs/setup/general-env.sh
python scripts/store.py compare --store stores/cup-broader --spec my_specs/object_pose.ttl \
    --rollout-log outputs/evidence/baseline/rollout.jsonl --no-save --no-figures --format text \
    --json outputs/evidence/broader/original-public-starts.json
```

## Evidence and report

| Artifact | Local location |
| --- | --- |
| Versioned LeRobot datasets | `datasets/m1461023/cup-baseline/`, `datasets/m1461023/cup-broader/` |
| Verification results and per-episode geometry | `outputs/evidence/<dataset>/verify.json`, `demo-quality.csv` |
| Course heatmaps | `stores/cup-<dataset>/figures/` |
| Native viewer and actual RGB frames | `outputs/evidence/baseline/viewer.png`, `.rrd`, `demo-*.png` |
| Training configurations, losses and weights | `outputs/logs/train-<run>.log`, `outputs/train/<run>/checkpoints/` |
| Public evaluations | `outputs/evidence/<run>/rollout.jsonl`, `compare.json`, `snapshots/` |
| Clonable local artifact repositories | `outputs/revisions/*.git`, `outputs/evidence/revisions.json` |

The revisions manifest records both datasets and all six evaluated checkpoints. On two boots the RTX 4090 with the open NVIDIA 580.196.07 kernel module logged a GSP RPC timeout (Xid 119) during collection. The four follow-up evaluations completed with the proprietary module at the same version and GSP firmware disabled. The earlier kernel evidence is in `outputs/setup/gpu-driver580-timeout.log` and `outputs/setup/gpu-second-timeout.log`. The follow-up run log and driver check are in `outputs/setup/public-after-driver.log` and `outputs/setup/gpu-proprietary-public.log`.

Build the figures, snapshot the finished artifacts, compile the report and check the local ZIP. On this workstation Typst is installed in the separate report environment. The packaging check verifies page count, the seven sections in order, identity, ZIP contents and the embedded PDF bytes.

```bash
source outputs/setup/general-env.sh
python experiments/report_figures.py
CUDA_VISIBLE_DEVICES="" python experiments/check_transfer.py
python experiments/snapshot_artifacts.py
outputs/report-tools/bin/python experiments/package_report.py
```
