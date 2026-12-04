"""Exercise the scripted collector without RGB. This diagnostic produces no training data."""

import argparse
import csv
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", required=True)
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
app = AppLauncher(headless=True).app

import gymnasium as gym
import torch
from isaaclab_tasks.utils import parse_env_cfg

import simulator.tasks
from simulator.datagen.state_machine.cup_stacking import CupStackingStateMachine

cfg = parse_env_cfg(args.task, device="cuda", num_envs=8)
cfg.use_joint_position_actions()
cfg.seed = args.seed
grade = cfg.terminations.success
cfg.scene.front = cfg.scene.wrist = None
cfg.observations.policy.front = cfg.observations.policy.wrist = None
cfg.terminations.success = cfg.terminations.time_out = cfg.recorders = None
env = gym.make(args.task, cfg=cfg).unwrapped
machine = CupStackingStateMachine()
args.output.parent.mkdir(parents=True, exist_ok=True)
with torch.inference_mode(), args.output.open("w", newline="") as stream:
    machine.setup(env)
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["attempt", "blue_x", "blue_y", "pink_x", "pink_y", "collector_accept", "graded_pose_seen", "graded_final_pose"])
    for batch in range(3):
        env.reset()
        machine.reset()
        positions = [env.scene[cup].data.root_pos_w - env.scene.env_origins for cup in ("blue_cup", "pink_cup")]
        starts = torch.cat([pos[:, :2] for pos in positions], dim=1).cpu().tolist()
        reached = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
        while not machine.is_episode_done:
            machine.pre_step(env)
            env.step(machine.get_action(env))
            machine.advance()
            final = grade.func(env, **grade.params)
            reached |= final
        for i, (xy, keep, ever, end) in enumerate(zip(starts, machine.success_mask(env).tolist(), reached.tolist(), final.tolist(), strict=True)):
            writer.writerow([batch * env.num_envs + i, *xy, int(keep), int(ever), int(end)])
        stream.flush()
env.close()
app.close()
