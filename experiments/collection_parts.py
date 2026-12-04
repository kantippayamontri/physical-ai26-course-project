"""Validate camera recordings against the generator log and merge the broader collection."""
import argparse
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import av
import numpy as np
import pyarrow.parquet as pq


def check_recording(root, log, attempts):
    info = json.loads((root / "meta/info.json").read_text())
    outcomes = re.findall(r"\[Data Usage\](\d+)/\d+ (success|fail)\.", log.read_text())
    assert [int(number) for number, _ in outcomes] == list(range(1, attempts + 1)), log
    assert sum(result == "success" for _, result in outcomes) == info["total_episodes"], root
    tab = pq.read_table(root / "data", columns=["index", "episode_index", "frame_index",
                                                 "observation.state", "action"]).to_pandas().sort_values("index")
    assert np.array_equal(tab["index"], np.arange(info["total_frames"]))
    episodes = tab.groupby("episode_index")
    assert list(episodes.groups) == list(range(info["total_episodes"]))
    for _, group in episodes:
        assert np.array_equal(group["frame_index"], np.arange(len(group)))
    for key, width in [("observation.state", 9), ("action", 8)]:
        values = np.stack(tab[key])
        assert values.shape == (len(tab), width) and np.isfinite(values).all(), key
    for camera in ("front", "wrist"):
        frames = 0
        for video in (root / "videos" / f"observation.images.{camera}").rglob("*.mp4"):
            with av.open(str(video)) as container:
                stream = container.streams.video[0]
                assert (stream.width, stream.height) == (640, 480)
                frames += stream.frames
        assert frames == len(tab), (camera, frames)
    print(f"{root.name}: {attempts} completed attempts, {len(episodes)} saved, {len(tab)} frames per camera")
    return len(tab)


def merge_broader():
    from lerobot.datasets.dataset_tools import merge_datasets
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    import torch

    repo = "m1461023/cup-broader"
    target = Path("datasets") / repo
    if target.exists():
        raise FileExistsError(target)
    parts = []
    for label, attempts in [("first", 33), ("continuation", 15)]:
        name = f"{repo}-{label}"
        root = Path("datasets") / name
        check_recording(root, Path(f"outputs/logs/collect-broader-{label}.log"), attempts)
        parts.append(LeRobotDataset(name, root=root))
    with TemporaryDirectory(dir=target.parent) as tmp:
        output = Path(tmp) / "merged"
        merged = merge_datasets(parts, repo, output)
        assert merged.num_episodes == sum(p.num_episodes for p in parts)
        assert len(merged) == sum(map(len, parts))
        offset = 0
        for part in parts:
            for index in (0, len(part) - 1):
                original, result = part[index], merged[offset + index]
                assert result["task"] == original["task"]
                for key in ("action", "observation.state", "observation.images.front", "observation.images.wrist"):
                    assert torch.equal(original[key], result[key]), (part.repo_id, index, key)
            offset += len(part)
        output.rename(target)
    print(f"Merged {merged.num_episodes} successful demonstrations into {target}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check")
    check.add_argument("dataset", type=Path)
    check.add_argument("log", type=Path)
    check.add_argument("completed_attempts", type=int)
    sub.add_parser("merge")
    args = parser.parse_args()
    if args.command == "check":
        check_recording(args.dataset, args.log, args.completed_attempts)
    else:
        merge_broader()
