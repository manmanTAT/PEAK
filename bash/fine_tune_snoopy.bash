#!/usr/bin/env bash
set -euo pipefail

GPU_ID="${GPU_ID:-6}"
PEAK="/home/jiangman/code/PEAK"
INSTANCE_ROOT="/data/jiangman/instance"
LR_UNET="${LR_UNET:-3e-5}"
CKPT_DIR="${INSTANCE_ROOT}/Snoopy/ckpt_lr${LR_UNET}"
EDIT_CKPT="${CKPT_DIR}/final.pt"

source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate PEAK
cd "${PEAK}"

echo "[1/2] fine_tune_object.py | 80 Snoopy training prompts"
CUDA_VISIBLE_DEVICES="${GPU_ID}" python scripts/fine_tune_object.py \
    --target_object Snoopy \
    --train_objects Snoopy \
    --feature_idxs results/object_features/Snoopy.json \
    --save_dir "${CKPT_DIR}" \
    --lr_unet "${LR_UNET}"

OBJECTS=("Snoopy" "Spongebob" "Pikachu" "Mickey" "Hello Kitty")
CONTENTS="$(IFS=,; echo "${OBJECTS[*]}")"

echo "[2/2] sample.py | 5 objects x 80 templates x 1 sample"
CUDA_VISIBLE_DEVICES="${GPU_ID}" python sample.py \
    --erase_type instance \
    --target_concept Snoopy \
    --contents "${CONTENTS}" \
    --mode edit \
    --num_samples 1 \
    --batch_size 1 \
    --save_root "${INSTANCE_ROOT}" \
    --edit_ckpt "${EDIT_CKPT}" \
    --sd_ckpt /data/jiangman/model/stable-diffusion-v1-4 \
    --seed 0

echo "Done."
echo "  ckpt: ${EDIT_CKPT}"
for obj in "${OBJECTS[@]}"; do
    echo "  samples: ${INSTANCE_ROOT}/Snoopy/${obj}/edit/final/"
done
