#!/usr/bin/env bash
# Run from the repository root in the general environment.
set -euo pipefail

run=${1:?Usage: bash experiments/train.sh baseline or broader}
case "$run" in baseline|broader) ;; *) exit 2 ;; esac
dataset="m1461023/cup-$run"
features='{"observation.state":{"type":"STATE","shape":[9]},"observation.images.front":{"type":"VISUAL","shape":[3,120,160]},"observation.images.wrist":{"type":"VISUAL","shape":[3,120,160]}}'
resize='{"resize":{"weight":1.0,"type":"Resize","kwargs":{"size":[120,160],"antialias":false}}}'

mkdir -p outputs/logs
lerobot-train \
    --dataset.repo_id="$dataset" --dataset.root="datasets/$dataset" \
    --dataset.image_transforms.enable=true --dataset.image_transforms.tfs="$resize" \
    --policy.type=act --policy.device=cuda --policy.input_features="$features" \
    --policy.chunk_size=60 --policy.n_action_steps=24 --policy.use_vae=false \
    --policy.dim_model=256 --policy.dim_feedforward=1024 --policy.n_heads=4 \
    --policy.n_encoder_layers=3 --policy.n_decoder_layers=1 \
    --policy.optimizer_lr=0.0001 --policy.optimizer_lr_backbone=0.00003 \
    --batch_size=12 --num_workers=6 --steps=2000 --seed=17 \
    --log_freq=25 --save_freq=1000 --eval_freq=0 \
    --policy.push_to_hub=false --wandb.enable=false \
    --job_name="cup-$run" --output_dir="outputs/train/$run" \
    2>&1 | tee "outputs/logs/train-$run.log"
