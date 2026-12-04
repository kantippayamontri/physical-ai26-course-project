"""Build report figures from logged LeRobot training losses and an actual demonstration."""
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.utils.utils import format_big_number
from torchvision.transforms.functional import to_pil_image


def loss_series(run, initial_step=0):
    config = json.loads(Path(f"outputs/train/{run}/checkpoints/last/pretrained_model/train_config.json").read_text())
    log = Path(f"outputs/logs/train-{run}.log").read_text()
    samples = re.findall(r"\bstep:(\S+)\s+smpl:[^\n]*?\bloss:([\d.]+)", log)
    steps = list(range(initial_step + config["log_freq"], config["steps"] + 1, config["log_freq"]))
    if [label for label, _ in samples] != [format_big_number(n) for n in steps]:
        raise ValueError(f"{run}: incomplete or out-of-order training log")
    return steps, [float(loss) for _, loss in samples]


def plot_losses(runs=("baseline", "broader"), output="outputs/evidence/training-loss.png"):
    fig, ax = plt.subplots(figsize=(7.0, 2.8), layout="constrained")
    summary = {}
    for run, label, color, style in [
        ("baseline", "Original positions", "#345985", "-"),
        ("broader", "Broader positions", "#b25328", "--"),
    ]:
        if run not in runs or not Path(f"outputs/train/{run}/checkpoints/002000/training_state/training_step.json").is_file():
            continue
        first_steps, first_losses = loss_series(run)
        steps, losses = list(first_steps), list(first_losses)
        if Path(f"outputs/train/{run}-10k/checkpoints/010000/training_state/training_step.json").is_file():
            later_steps, later_losses = loss_series(run + "-10k", initial_step=first_steps[-1])
            steps.extend(later_steps)
            losses.extend(later_losses)
        ax.plot(steps, losses, color=color, linestyle=style, linewidth=1.7, label=label)
        ax.scatter([first_steps[-1], steps[-1]], [first_losses[-1], losses[-1]], s=18, color=color)
        summary[run] = {"first": losses[0], "at_2k": first_losses[-1], "last": losses[-1], "updates": steps[-1]}
        print(f"{run}: {len(steps)} averages, {summary[run]}")
    if not summary:
        raise ValueError("No completed ACT training run")
    ax.axvline(2000, color="#808d94", linewidth=0.8, linestyle=":")
    ax.set(xlabel="Optimizer update", ylabel="Mean masked L1 loss",
           xlim=(0, max(r["updates"] for r in summary.values())), ylim=(0, None))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#d9dee2", linewidth=0.6)
    ax.legend(frameon=False)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    if output == "outputs/evidence/training-loss.png":
        Path("outputs/evidence/loss-summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def save_demo_frames():
    repo_id = "m1461023/cup-baseline"
    dataset = LeRobotDataset(repo_id, root=Path("datasets") / repo_id, episodes=[0])
    for label, i, camera in [
        ("start", 0, "front"),
        ("lift", len(dataset) // 2, "wrist"),
        ("end", len(dataset) - 1, "front"),
    ]:
        frame = dataset[i]
        assert int(frame["episode_index"]) == 0 and int(frame["frame_index"]) == i
        to_pil_image(frame[f"observation.images.{camera}"]).save(f"outputs/evidence/baseline/demo-{label}.png")
        print(f"{label}: episode 0, frame {i}, {camera} camera")


if __name__ == "__main__":
    plot_losses()
    save_demo_frames()
