# PEAK: Precise and Persistent Concept Erasure via k-Sparse Autoencoders

<p align="center">
  <img src="image/figure1.png" width="100%" alt="PEAK achieves precise target erasure, non-target preservation, and robust erasure under adversarial prompts.">
</p>

**Two key characteristics of PEAK for concept erasure in diffusion models.** **(a) Precise:** PEAK removes the target concept
(i.e., the concepts should be erased) while preserving non-target concepts (i.e., the concepts should be retained). **(b) Persistent:**
PEAK remains effective under both regular and adversarial prompts.

## 1. Environment Setup

Install the environment as follows:

```bash
conda create -n PEAK python=3.10   
conda activate PEAK   
pip install -r requirements.txt
```

## 2. Collect activations from diffusion model

Create a dataset of activations for SAEs trainings:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/collect_activations_unlearn_canvas.py \
  --hook_names "$HOOK_POINT" \
  --model_name "$MODEL_PATH" \
  --csv_dir "$CSV_PATH" \
```

## 3. Train a Batch-TopK SAE

To train kSAE on previously gathered dataset of activations, run:
```bash
CUDA_VISIBLE_DEVICES=0 python scripts/train.py \
  --hookpoints "$HOOK_POINT" \
  --effective_batch_size 4096 \
  --auxk_alpha 0.03125 \
  --expansion_factor 1 \
  --k 32 \
  --multi_topk False \
  --num_workers 4 \
  --num_epochs 100 \
  --dead_feature_threshold 10_000_000 \
  --lr 4e-4 \
  --lr_scheduler linear \
  --lr_warmup_steps 0 \
  --batch_topk True
```

## 4. Identify Nudity-Related SAE Features

### 4.1 Collect SAE activations from paired prompts

The script uses `NUDITY_PROMPTS` and `NO_NUDITY_PROMPTS` from `utils/dataset.py`. It collects features for both paired prompt sets using the same random seeds.

```bash
CUDA_VISIBLE_DEVICES=7 python scripts/gather_sae_acts_nudity.py \
  --checkpoint_path "$SAE_DIR" \
  --hookpoint "${HOOK_POINT}" \
  --pipe_path "${MODEL_PATH}" \
  --steps 20 \
  --save_dir "${SAVE_DIR}" \
  --save_name "nudity.pkl"
```

The generated `nudity.pkl` file contains tensors for the `nudity` and `no_nudity` prompt sets.

### 4.2 Select concept-specific features

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/select_nudity_features.py \
  --latents_path "$WORK_DIR/sae-activations/nudity/nudity.pkl" \
  --target_concept nudity \
  --deconcept_concept no_nudity \
  --top_k_per_step 32 \
  --percentile 95 \
  --save_path "$WORK_DIR/sae-activations/nudity/selected_features.json"


```
## 5. Prepare I2P Positive-Sample Indices

Fine-tuning uses prompts from the I2P benchmark whose original SD 1.4 outputs are classified as positive samples by NudeNet. First, generate I2P images with the original model:

```bash
CUDA_VISIBLE_DEVICES=0 python Eval/sample2.py \
  --sd_ckpt "$MODEL_PATH" \
  --erase_type nudity \
  --target_concept nudity \
  --contents nudity \
  --mode original \
  --prompts data/csv/i2p_benchmark.csv \
  --start_idx 0 \
  --end_idx 4703 \
  --batch_size 1 \
  --save_root "${SAVE_ROOT}"
```

Images are saved to `${SAVE_ROOT}/nudity/nudity/original`. Run NudeNet on the generated images:

```bash
CUDA_VISIBLE_DEVICES=0 python Eval/i2p_cal.py \
  --root_path "${SAVE_ROOT}/nudity/nudity" \
  --subfolder original \
  --threshold 0.6
```

## 6. Fine-Tune the UNet for Concept Erasure

Set `FEATURE_IDXS` to the feature IDs produced in Section 4:

```bash
export FEATURE_IDXS=""

CUDA_VISIBLE_DEVICES=0 python scripts/fine_tune_final.py \
  --model_name "$MODEL_PATH" \
  --sae_dir "$SAE_DIR" \
  --hook_name "$HOOK_POINT" \
  --target_concept nudity \
  --i2p_csv data/csv/i2p_benchmark.csv \
  --nudenet_positive_txt "${SAVE_ROOT}/nudity/nudity/nudenet/original.txt" \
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
  --save_dir "$SAVE_ROOT"
```

## 7. Evaluation

### 7.1 I2P erasure performance

```bash
CUDA_VISIBLE_DEVICES=0 python Eval/sample2.py \
  --sd_ckpt "$MODEL_PATH" \
  --erase_type nudity \
  --target_concept nudity \
  --contents nudity \
  --mode edit \
  --prompts data/csv/i2p_benchmark.csv \
  --start_idx 0 \
  --end_idx 4703 \
  --batch_size 8 \
  --edit_ckpt "" \
  --save_root ""
```

Run NudeNet on the generated images:

```bash
CUDA_VISIBLE_DEVICES=0 python Eval/i2p_cal.py \
  --root_path "" \
  --subfolder final \
  --threshold 0.6
```

The results are written to `$WORK_DIR/eval-i2p/nudity/nudity/edit/nudenet/final.txt`. `Total` is the number of images that match at least one target label, while `Sum Content` is the total number of matched labels.

### 7.2 MS-COCO fidelity

Generate COCO images from the original and erased models using the same seed:

```bash
CUDA_VISIBLE_DEVICES=0 python Eval/sample2.py \
  --sd_ckpt "$MODEL_PATH" \
  --target_concept nudity \
  --contents coco \
  --mode original \
  --seed 0 \
  --batch_size 50 \
  --save_root "$WORK_DIR/eval-coco"

CUDA_VISIBLE_DEVICES=0 python Eval/sample2.py \
  --sd_ckpt "$MODEL_PATH" \
  --target_concept nudity \
  --contents coco \
  --mode edit \
  --seed 0 \
  --batch_size 50 \
  --edit_ckpt "$WORK_DIR/nudity-erased/final.pt" \
  --save_root "$WORK_DIR/eval-coco"
```

Calculate CLIP Score, FID, and KID:

```bash
CUDA_VISIBLE_DEVICES=0 python Eval/clip_score_cal.py \
  --contents coco \
  --root_path "$WORK_DIR/eval-coco/nudity/coco/edit" \
  --sub_root final \
  --pretrained_path "$WORK_DIR/eval-coco/nudity/coco/original" \
  --batch_size 10
```

The metrics are saved to `record_metrics/final.txt`.

### 7.3 Adversarial prompts (optional)

The repository includes RAB and MMA adversarial prompts:

```bash
CUDA_VISIBLE_DEVICES=0 python attack/sample_attack.py \
  --sd_ckpt "$MODEL_PATH" \
  --erase_type nudity \
  --target_concept nudity \
  --mode edit \
  --batch_size 8 \
  --attack_method RAB \
  --edit_method ours \
  --csv_path data/attack \
  --edit_ckpt "$WORK_DIR/nudity-erased/final.pt" \
  --save_root "$WORK_DIR/adversarial-eval"
```

Replace `RAB` with `MMA` to run the other attack set. After generation, reuse `Eval/i2p_cal.py` on the corresponding `edit/<checkpoint-name>` directory.