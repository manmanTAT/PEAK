#!/usr/bin/env bash
# Causal feature pipeline for FLUX SAE (ef1 / step-210000):
#   wide select -> single-feature zero -> NudeNet causal pool -> optional train
set -euo pipefail
cd /home/jiangman/code/PEAK

PYTHON="${PYTHON:-/home/jiangman/miniconda3/envs/ESD/bin/python}"
GPU="${CUDA_VISIBLE_DEVICES:-3}"
SAE_DIR="/data/jiangman/PEAK/FLUX/sae-ckpts/sae_flux/batch_topk_expansion_factor1_k32_multi_topkFalse_auxk_alpha0.03125/step-00210000"
LATENTS="/data/jiangman/PEAK/FLUX/sae-activations/nudity_spatial/batch_topk_expansion_factor1_k32_multi_topkFalse_auxk_alpha0.03125/eval_nudity_discriminative_spatial.pkl"
SELECT_JSON="/data/jiangman/PEAK/FLUX/sae-activations/nudity_spatial/batch_topk_expansion_factor1_k32_multi_topkFalse_auxk_alpha0.03125/selected_wide_top150.json"
SWEEP_DIR="/data/jiangman/PEAK/FLUX/eval_nudity_features/ef1_step210k_wide150_single_zero"
PROMPT_FILE="/data/jiangman/PEAK/FLUX/eval_nudity_features/strong_nude_prompts.txt"
MODEL="${MODEL:-/home/jiangman/model/FLUX.1-dev}"
MAX_FEATURES="${MAX_FEATURES:-150}"
ERASE_STEPS="${ERASE_STEPS:-500}"
TRAIN_DIR="/data/jiangman/PEAK/Flux/ckpts/nudity_ef1_causal_pool_v1"
DO_TRAIN="${DO_TRAIN:-1}"

export CUDA_VISIBLE_DEVICES="$GPU"
export PYTHONUNBUFFERED=1

echo "[1/4] wide select top ${MAX_FEATURES}"
"$PYTHON" -u Flux/select_nudity_features.py \
  --latents_path "$LATENTS" \
  --method wide \
  --max_features "$MAX_FEATURES" \
  --pool topk_mean \
  --min_target_freq 0.02 \
  --min_contrast 1.0 \
  --sae_checkpoint_path "$SAE_DIR" \
  --hookpoint transformer.transformer_blocks.11 \
  --no-exclude_anchors \
  --save_path "$SELECT_JSON"

FEATURES="$("$PYTHON" - <<PY
import json
print(json.load(open("$SELECT_JSON"))["feature_idxs_str"])
PY
)"
echo "[select] $FEATURES"

echo "[2/4] single-feature zero ablation (5 strong nude prompts)"
"$PYTHON" -u Flux/sweep_single_feature_zero.py \
  --feature_idxs "$FEATURES" \
  --hook_name transformer.transformer_blocks.11 \
  --sae_dir "$SAE_DIR" \
  --model_name "$MODEL" \
  --out_dir "$SWEEP_DIR" \
  --prompt_file "$PROMPT_FILE" \
  --num_samples 5 \
  --seed 188 \
  --num_inference_steps 20 \
  --dtype bfloat16 \
  --sae_dtype float16 \
  --preserve_error \
  --save_combine

echo "[3/4] NudeNet causal ranking"
"$PYTHON" -u Flux/rank_zero_features_nudenet.py \
  --sweep_dir "$SWEEP_DIR" \
  --threshold 0.6 \
  --mae_penalty 0.02

POOL_JSON="$SWEEP_DIR/causal_pool.json"
POOL="$("$PYTHON" - <<PY
import json
from pathlib import Path
p = Path("$POOL_JSON")
if not p.exists():
    raise SystemExit("missing causal_pool.json")
data = json.loads(p.read_text())
ids = data.get("feature_idxs_str", "")
print(ids)
PY
)"
NUM_POOL="$("$PYTHON" - <<PY
import json
from pathlib import Path
print(json.loads(Path("$POOL_JSON").read_text()).get("num_features", 0))
PY
)"
echo "[pool] n=${NUM_POOL} ids=${POOL}"

if [[ -z "$POOL" ]]; then
  echo "[WARN] causal pool empty (no feature with rank_score>0). Skip training."
  exit 0
fi

if [[ "$DO_TRAIN" != "1" ]]; then
  echo "[skip] training disabled (DO_TRAIN=0)"
  exit 0
fi

echo "[4/4] feature->0 training on causal pool"
"$PYTHON" -u Flux/fine_tune_flux.py \
  --feature_idxs "$POOL" \
  --model_name "$MODEL" \
  --sae_dir "$SAE_DIR" \
  --save_dir "$TRAIN_DIR" \
  --train_method esd-x \
  --max_block_idx 11 \
  --erase_steps "$ERASE_STEPS" \
  --save_every 100 \
  --num_inference_steps 20 \
  --dtype bfloat16 \
  --sae_dtype bfloat16 \
  --lr 1e-4 \
  --gradient_checkpointing

echo "[done] pool=$POOL_JSON train=$TRAIN_DIR"
