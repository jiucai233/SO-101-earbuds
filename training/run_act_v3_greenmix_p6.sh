#!/bin/bash
set -e
cd /Users/jiucai/my_codes/lerobot

# 1. Primary deployable model: ACT on 50% raw + 50% GreenAug texture mix, pause-capped (K=6), chunk=50
caffeinate -i uv run lerobot-train \
  --dataset.repo_id=local/so101_earbuds_v3_greenmix_p6 \
  --dataset.root=$HOME/.cache/huggingface/lerobot/local/so101_earbuds_v3_greenmix_p6 \
  --dataset.image_transforms.enable=true \
  --policy.type=act \
  --policy.chunk_size=50 \
  --policy.n_action_steps=10 \
  --policy.device=mps \
  --policy.push_to_hub=false \
  --batch_size=8 \
  --steps=80000 \
  --save_freq=10000 \
  --log_freq=200 \
  --num_workers=4 \
  --seed=1000 \
  --output_dir=outputs/train/act_so101_earbuds_v3_greenmix_p6_c50 \
  --job_name=act_so101_earbuds_v3_greenmix_p6_c50 \
  --wandb.enable=false

echo "ACT GREENMIX_P6 DONE"
