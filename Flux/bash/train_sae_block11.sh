#!/usr/bin/env bash
set -euo pipefail

cd /home/jiangman/code/PEAK

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-3}" \
/home/jiangman/miniconda3/envs/PEAK/bin/python Flux/train_sae.py \
  --hookpoints transformer.transformer_blocks.11 \
  --activations_base /data/jiangman/PEAK/FLUX/activations \
  --save_root /data/jiangman/PEAK/FLUX/sae-ckpts \
  --wandb_project sae_flux \
  --effective_batch_size 4096 \
  --auxk_alpha 0.03125 \
  --expansion_factor 2 \
  --k 32 \
  --multi_topk False \
  --num_workers 4 \
  --num_epochs 100 \
  --dead_feature_threshold 10000000 \
  --lr 4e-4 \
  --lr_scheduler linear \
  --lr_warmup_steps 0 \
  --batch_topk True
