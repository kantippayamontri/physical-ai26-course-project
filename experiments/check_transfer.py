"""Score ACT's first action on recorded frames from the other, unseen collection."""
import json
from pathlib import Path

import pyarrow.parquet as pq
import torch
from torch.nn.functional import interpolate
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors


FRAMES = (0, 120, 237, 259, 340, 475, 530, 594)


def load_act(path):
    config = PreTrainedConfig.from_pretrained(path, local_files_only=True, cli_overrides=["--device=cpu"])
    policy = ACTPolicy.from_pretrained(path, config=config, local_files_only=True, strict=True).eval()
    pre, post = make_pre_post_processors(config, pretrained_path=path,
                                         preprocessor_overrides={"device_processor": {"device": "cpu"}},
                                         postprocessor_overrides={"device_processor": {"device": "cpu"}})
    return policy, pre, post


@torch.inference_mode()
def score(training, heldout):
    models = {}
    for name, step in [(training, 2000), (training + "-10k", 10000)]:
        checkpoint = Path("outputs/train") / name / "checkpoints" / f"{step:06d}" / "pretrained_model"
        if (checkpoint / "model.safetensors").is_file():
            models[name] = load_act(checkpoint)
    if not models:
        return {}
    repo = "m1461023/cup-" + heldout
    root = Path("datasets") / repo
    data = LeRobotDataset(repo, root=root)
    rows = pq.read_table(root / "data", columns=["episode_index", "frame_index", "index"]).to_pandas()
    totals = {name: {"arm_error": 0., "correct": 0} for name in models}
    for episode, group in rows.groupby("episode_index"):
        indices = group.set_index("frame_index").loc[list(FRAMES), "index"]
        samples = [data[int(i)] for i in indices]
        assert all(int(s["episode_index"]) == episode and int(s["frame_index"]) == f
                   for s, f in zip(samples, FRAMES, strict=True))
        obs = {"observation.state": torch.stack([s["observation.state"] for s in samples])}
        actions = torch.stack([s["action"] for s in samples])
        for camera in ("front", "wrist"):
            key = f"observation.images.{camera}"
            pixels = (torch.stack([s[key] for s in samples]) * 255).round().to(torch.uint8)
            # The course's deployed adapter resizes uint8, then scales to [0, 1].
            obs[key] = interpolate(pixels, size=(120, 160), mode="bilinear", align_corners=False).float() / 255
        for name, (model, pre, post) in models.items():
            assert all(f.shape[-2:] == (120, 160) for f in model.config.image_features.values())
            predicted = post(model.predict_action_chunk(pre(dict(obs)))[:, 0])
            assert predicted.shape == actions.shape and torch.isfinite(predicted).all()
            totals[name]["arm_error"] += (predicted[:, :7] - actions[:, :7]).abs().sum().item()
            totals[name]["correct"] += ((predicted[:, 7] >= 0) == (actions[:, 7] >= 0)).sum().item()
    n = data.num_episodes * len(FRAMES)
    return {name: {"heldout_dataset": repo, "episodes": data.num_episodes, "frame_indices": FRAMES,
                   "frames": n, "arm_mae_rad": total["arm_error"] / (7 * n),
                   "gripper_correct": total["correct"]} for name, total in totals.items()}


if __name__ == "__main__":
    torch.set_num_threads(2)
    results = {**score("baseline", "broader"), **score("broader", "baseline")}
    dest = Path("outputs/evidence/act-transfer.json")
    dest.write_text(json.dumps(results, indent=2) + "\n")
    for name, result in results.items():
        print(name, result)
