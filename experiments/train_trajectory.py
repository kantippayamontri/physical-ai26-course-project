"""Fit one regularized least-squares trajectory model to recorded LeRobot episodes."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq
import torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.processor_act import make_act_pre_post_processors
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

from scripts.cup_trajectory import CupTrajectoryConfig, CupTrajectoryPolicy, wrist_features


def fit(features, actions, penalty):
    center = np.nanmean(features, axis=0)
    if not np.isfinite(center).all():
        raise ValueError("Both cups must be visible in at least one training episode")
    scale = np.maximum(np.nanstd(features, axis=0), 1e-5)
    z = np.nan_to_num((features - center) / scale).clip(-3.5, 3.5)
    design = np.c_[np.ones(len(z)), z]
    ridge = np.diag([0.] + [penalty] * z.shape[1])
    targets = actions.reshape(len(actions), -1)
    weights = np.linalg.solve(design.T @ design + ridge, design.T @ targets)
    return center, scale, weights.reshape(design.shape[1], *actions.shape[1:])


def train(repo_id, output):
    if output.exists():
        raise FileExistsError(output)
    root = Path("datasets") / repo_id
    data = LeRobotDataset(repo_id, root=root)
    rows = pq.read_table(root / "data", columns=["index", "episode_index", "frame_index", "action"]).to_pandas()
    features, targets, homes = [], [], []
    for episode, group in rows.sort_values("index").groupby("episode_index"):
        assert np.array_equal(group["frame_index"], np.arange(len(group)))
        obs = data[int(group.iloc[0]["index"])]
        assert int(obs["episode_index"]) == episode and int(obs["frame_index"]) == 0
        features.append(wrist_features(obs["observation.images.wrist"], obs["observation.state"][6]))
        targets.append(np.stack(group["action"]))
        homes.append(obs["observation.state"][:7].numpy())
    x, y = np.asarray(features), np.stack(targets)
    assert len(x) == data.num_episodes and y.shape[-1] == 8 and np.isfinite(y).all()

    penalty = 0.15
    heldout_errors, mean_errors = [], []
    for i in range(len(x)):
        keep = np.arange(len(x)) != i
        center, scale, weights = fit(x[keep], y[keep], penalty)
        point = np.r_[1., np.nan_to_num((x[i] - center) / scale).clip(-3.5, 3.5)]
        predicted = np.einsum("f,fta->ta", point, weights)
        heldout_errors.append(np.abs(predicted[:, :7] - y[i, :, :7]).mean())
        mean_errors.append(np.abs(y[keep, :, :7].mean(axis=0) - y[i, :, :7]).mean())
    center, scale, weights = fit(x, y, penalty)
    config = CupTrajectoryConfig(
        device="cpu", push_to_hub=False, trajectory_length=y.shape[1],
        input_features={
            "observation.images.wrist": PolicyFeature(FeatureType.VISUAL, (3, 480, 640)),
            "observation.images.front": PolicyFeature(FeatureType.VISUAL, (3, 120, 160)),
            "observation.state": PolicyFeature(FeatureType.STATE, (9,)),
        },
        output_features={"action": PolicyFeature(FeatureType.ACTION, (8,))},
    )
    model = CupTrajectoryPolicy(config)
    buffers = [(model.center, center), (model.scale, scale), (model.coefficients, weights),
               (model.home, np.r_[np.mean(homes, axis=0), np.sign(y[:, 0, 7].mean())]),
               (model.lower, y[..., :7].min(axis=(0, 1))), (model.upper, y[..., :7].max(axis=(0, 1)))]
    with torch.no_grad():
        for destination, value in buffers:
            destination.copy_(torch.as_tensor(value, dtype=destination.dtype))

    metrics = {
        "method": "ridge regression from opening wrist-camera centroids and measured joint 7",
        "dataset": {"repo_id": repo_id, "root": str(root)}, "episodes": len(x),
        "frames_per_episode": y.shape[1], "ridge": penalty,
        "fully_visible_opening_frames": int(np.isfinite(x).all(axis=1).sum()),
        "leave_one_episode_out_arm_mae_rad": float(np.mean(heldout_errors)),
        "leave_one_episode_out_mean_trajectory_arm_mae_rad": float(np.mean(mean_errors)),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        saved = Path(temp) / "pretrained_model"
        model.save_pretrained(saved)
        for processor in make_act_pre_post_processors(config):
            processor.save_pretrained(saved)
        (saved / "train_config.json").write_text(json.dumps(metrics, indent=2) + "\n")
        reloaded = get_policy_class(config.type).from_pretrained(saved, local_files_only=True, strict=True)
        pre, post = make_pre_post_processors(reloaded.config, pretrained_path=saved)
        sample = data[0]
        obs = pre({k: sample[k] for k in config.input_features})
        with torch.inference_mode():
            for _ in range(config.settle_steps):
                assert torch.equal(post(reloaded.select_action(obs))[0], model.home)
            first = post(reloaded.select_action(obs))
            assert first.shape == (1, 8) and torch.isfinite(first).all()
            assert torch.equal(first, post(reloaded.plan[:, 0]))
        saved.rename(output)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo_id")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    train(args.repo_id, args.output)
