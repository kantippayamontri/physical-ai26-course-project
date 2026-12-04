"""Check saved demonstrations against the public stacking criterion, frame by frame."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def main(root: Path) -> None:
    meta = json.loads((root / "meta/info.json").read_text())
    columns = ["episode_index", "frame_index", "object_position.blue_cup", "object_position.pink_cup"]
    frames = pq.read_table(root / "data", columns=columns).to_pandas()
    frames = frames.sort_values(["episode_index", "frame_index"])
    episodes = frames.groupby("episode_index")
    assert len(frames) == meta["total_frames"] and len(episodes) == meta["total_episodes"]
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["episode", "frames", "graded_pose_seen", "graded_final_pose", "final_dx_m", "final_dy_m", "final_dz_m"])
    for index, episode in episodes:
        assert np.array_equal(episode["frame_index"], np.arange(len(episode)))
        delta = np.stack(episode[columns[2]]) - np.stack(episode[columns[3]])
        stacked = (np.abs(delta[:, :2]) <= 0.02).all(axis=1) & (delta[:, 2] >= 0.08) & (delta[:, 2] <= 0.10)
        writer.writerow([index, len(episode), int(stacked.any()), int(stacked[-1]), *delta[-1]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    main(parser.parse_args().dataset)
