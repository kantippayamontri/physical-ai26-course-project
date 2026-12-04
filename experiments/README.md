# Cup Stacking on the course workstation

Kan Tippayamontri · m1461023 · individual Entry Level project

The local branch is `entry/cup-stacking`. It builds on course commit `c167fd01ba2182773e3c1ebc9c0231b60b691536` with Isaac Lab `4df6560e187f2cc66685b41b21b259f4485d0c22`, Isaac Sim 5.1.0 and LeRobot 0.4.4. The public evaluator is `eval/cup_stacking_eval.py`, SHA-256 `5e9afa822474f600885af7c8a79fa6d0b5988bf34450e8aca6e582d06f6b83cf`.

## Resume after the driver switch

The camera-enabled recorder crashed in `librtx.scenedb.plugin.so` before recording its first frame on NVIDIA 620.73.04. The original log is in `outputs/setup/renderer-driver-620.log`. Ubuntu's package solver found driver 580.196.07 and a signed module for kernel `7.0.0-44-generic`. The workstation owner can install them and reboot after saving open work. [Isaac Sim renderer issue](https://github.com/isaac-sim/IsaacSim/issues/912)

```bash
sudo apt install nvidia-driver-580-open linux-modules-nvidia-580-open-generic-hwe-26.04
sudo reboot
```

After login, confirm that the active driver starts with `580.` and run the baseline from the existing checkout.

```bash
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
cd /home/kan/Desktop/Study/physical_ai/hw3/physical-ai26-course-project
bash experiments/run.sh baseline collect
```

## Run the two iterations

Each stage uses the local virtual environment for that job. `collect` protects existing datasets. If a run stops partway through, inspect its log and its dataset or checkpoint before restarting it. A completed stage can be followed directly by the next one.

```bash
bash experiments/run.sh baseline verify
bash experiments/run.sh baseline view
bash experiments/run.sh baseline train
bash experiments/run.sh baseline rollout
bash experiments/run.sh baseline compare
```

Inspect `outputs/evidence/baseline/compare.json` and the example frames. The wider start regions in the second configuration address the missing positions observed in the scripted pilot. If the recorded data or policy reveal a different problem, use that evidence in deciding what to change. Run the second collection, verification, viewing, training, rollout and comparison with `bash experiments/run.sh broader all`.

| Stage | Local evidence |
| --- | --- |
| Collection | `datasets/m1461023/cup-{baseline,broader}/` contains the actual LeRobot v3 episodes and both RGB streams. The generator logs the attempted and accepted counts in `outputs/logs/`. |
| Verification | `outputs/evidence/<run>/verify.json`, `demo-quality.csv` and `stores/cup-<run>/figures/` give pose coverage and per-episode quality. A measured shortfall is a result. |
| Inspection | `outputs/evidence/<run>/viewer.png` and the Rerun `.rrd` show the first saved demonstration. Use the local LeRobot viewer to inspect additional episodes. |
| Training | `outputs/logs/train-<run>.log` contains losses every 25 updates. `outputs/train/<run>/checkpoints/` holds the two scheduled checkpoints. |
| Evaluation | `outputs/evidence/<run>/rollout.jsonl`, `snapshots/` and `compare.json` contain trial outcomes, example frames and the official within/beyond-coverage comparison. |

## Experiment design and existing evidence

The object-pose spec uses two by two cells per cup. The blue cup spans x = 8.80–9.00 m, the pink cup spans x = 9.00–9.20 m, and both span y = 6.38–6.58 m. Each cell needs at least two accepted episodes. The broader collection changes the cup reset positions while retaining the original lighting, language sampling, controller and minimum cup separation. Both RGB runs are configured for 48 attempts, three parallel environments and separate recorded datasets. Seeds are 1701 and 1702. Each ACT model will receive the same 2,000-update budget and train seed 17. Its final checkpoint will run 24 public trials at seed 42, with three parallel environments and the public 20-second limit. Examine initial conditions in the rollout logs before drawing paired conclusions.

The two completed diagnostics used eight environments, three rounds, the scripted state machine and disabled cameras. Each CSV row in `pilot/` records one actual attempt and the two cups' initial positions. The script captured both the collector's final acceptance flag and the stricter stacking condition throughout the trajectory.

| Physics pilot | Attempts | Accepted | Strict pose reached | Strict final pose | Cells with ≥2 accepted starts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 24 | 16 | 20 | 16 | 3/8 |
| Broader | 24 | 15 | 16 | 15 | 7/8 |

These counts describe the scripted pilot. Camera-enabled datasets, trained policies, rollout success rates and course-verifier figures are pending. The draft report reads the pilot CSVs directly. To rebuild it on this workstation, run the following command from the repository root.

```bash
outputs/report-tools/bin/python -c 'import typst; typst.compile("experiments/report.typ", output="../report-draft.pdf")'
```

For the final report, replace the pilot-only results with the measured dataset and policy results, plot the two loss curves, inspect and caption representative successes and failures, and include denominators for coverage groups. A group with zero trials has an undefined success rate. Public repositories and artifact revisions can be added when publication is authorized. The final submission filename is `m1461023_cp.zip` with `report.pdf` at its root.
