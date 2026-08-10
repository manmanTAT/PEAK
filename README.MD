# PEAK: Precise and Persistent Concept Erasure via k-Sparse Autoencoders
<a href="https://huggingface.co/manmanjiangTAT/PEAK">
  <img src="https://img.shields.io/badge/Model_on-🤗-yellow.svg">
</a>

PEAK erases target concepts from diffusion models while preserving unrelated concepts and remaining robust to adversarial prompts.

<p align="center">
  <img src="image/figure1.png" width="100%" alt="PEAK overview">
</p>

## Setup

```bash
conda create -n PEAK python=3.10
conda activate PEAK
pip install -r requirements.txt
```

Set the paths used below:

```bash
export MODEL_PATH="CompVis/stable-diffusion-v1-4"
export HOOK_POINT="unet.up_blocks.1.attentions.1"
export ACTIVATIONS_DIR="activations/laion-coco-aesthetic/stable-diffusion-v1-4/output"
export SAE_DIR="sae-ckpts/<run>"
export WORK_DIR="results/peak"
```

Replace `SAE_DIR` with the directory containing the hook-specific SAE checkpoint.

## Reproduction

### 1. Collect diffusion-model activations

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/collect_activations_unlearn_canvas.py \
  --hook_names "$HOOK_POINT" \
  --model_name "$MODEL_PATH" \
  --csv_dir data/csv
```

### 2. Train the Batch-TopK SAE

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/train.py \
  --hookpoints "$HOOK_POINT" \
  --activations_base "$ACTIVATIONS_DIR" \
  --effective_batch_size 4096 \
  --auxk_alpha 0.03125 \
  --expansion_factor 1 \
  --k 32 \
  --batch_topk True \
  --num_workers 4 \
  --num_epochs 100 \
  --dead_feature_threshold 10000000 \
  --lr 4e-4 \
  --lr_scheduler linear \
  --lr_warmup_steps 0
```

### 3. Identify target SAE features

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/gather_sae_acts_nudity.py \
  --checkpoint_path "$SAE_DIR" \
  --hookpoint "$HOOK_POINT" \
  --pipe_path "$MODEL_PATH" \
  --steps 20 \
  --save_dir "$WORK_DIR/sae-activations/nudity" \
  --save_name nudity.pkl

python scripts/select_nudity_features.py \
  --latents_path "$WORK_DIR/sae-activations/nudity/nudity.pkl" \
  --target_concept nudity \
  --deconcept_concept no_nudity \
  --top_k_per_step 32 \
  --percentile 95 \
  --save_path "$WORK_DIR/sae-activations/nudity/selected_features.json"
```

Copy `feature_idxs_str` from `selected_features.json`:

```bash
export FEATURE_IDXS="<comma-separated feature IDs>"
```

### 4. Fine-tune the UNet

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/fine_tune_final.py \
  --model_name "$MODEL_PATH" \
  --sae_dir "$SAE_DIR" \
  --hook_name "$HOOK_POINT" \
  --target_concept nudity \
  --i2p_csv data/csv/i2p_benchmark.csv \
  --nudenet_positive_txt "$WORK_DIR/i2p/nudity/nudity/nudenet/original.txt" \
  --feature_idxs "$FEATURE_IDXS" \
  --unet_train_method esd-x \
  --lr_unet 5e-5 \
  --lambda_feature_preserve 0.02 \
  --rollout_steps 8 \
  --num_inference_steps 20 \
  --batch_size 8 \
  --erase_steps 100 \
  --save_every 100 \
  --dtype bfloat16 \
  --save_dir "$WORK_DIR/checkpoints"
```

### 5. Evaluate I2P erasure

```bash
export EDIT_CKPT="$WORK_DIR/checkpoints/<checkpoint>.pt"

CUDA_VISIBLE_DEVICES=0 python Eval/sample2.py \
  --sd_ckpt "$MODEL_PATH" \
  --erase_type nudity --target_concept nudity --contents nudity \
  --mode edit --prompts data/csv/i2p_benchmark.csv \
  --start_idx 0 --end_idx 4703 --batch_size 8 \
  --edit_ckpt "$EDIT_CKPT" \
  --save_root "$WORK_DIR/eval"

CUDA_VISIBLE_DEVICES=0 python Eval/i2p_cal.py \
  --root_path "$WORK_DIR/eval/nudity/nudity/edit" \
  --subfolder "$(basename "$EDIT_CKPT" .pt)" \
  --threshold 0.6
```

For COCO fidelity and adversarial evaluation, use `Eval/clip_score_cal.py` and `attack/sample_attack.py`, respectively.
