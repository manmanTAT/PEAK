GPUS=(0 1 2 3)
NUM_GPUS=${#GPUS[@]}
GPU_IDX=0
PIDS=()

train_param_groups=(
  # "esd-u"
  "esd-x"
)

lr_unet_list=(
  "2e-5"
)

percentile_list=(
  "99.999" "99.995" "99.99" "99.98"
)

iter_list=(1000)

SAE_NAME="batch_topk_expansion_factor16_k32_multi_topkFalse_auxk_alpha0.03125"
HOOK_NAME="unet.up_blocks.1.attentions.1"
PRECOMPUTED_PROTO_PATH="sae-activations/nudity/${SAE_NAME}/precomputed_i2p_nudity_coco_1000_guidance_scale_7.5_${HOOK_NAME}.pkl.pt"
# EXTRA_FEATURE_DIXS="1412"

run_training() {
  lr_unet=$1
  gpu_id=$2
  unet_train_method=$3
  percentile=$4

  tag="${unet_train_method}_lr${lr_unet}_percentile${percentile}"
  ckpt_path="log/nudity/percentile_${percentile}/${unet_train_method}/lr_${lr_unet}/ckpt"
  # ckpt_path="checkpoint/nudity/percentile_${percentile}/${unet_train_method}/lr_${lr_unet}/${EXTRA_FEATURE_DIXS}/ckpt"
  
  echo "[GPU $gpu_id] >>> Start Training $tag"

  CUDA_VISIBLE_DEVICES=$gpu_id python scripts/fine_tune_unet.py \
    --sae_dir "/ZhangJinHaoAI2022/jiangman/PEAK/sae-ckpts/${SAE_NAME}" \
    --target_concept nudity \
    --hook_name "${HOOK_NAME}" \
    --unet_train_method "${unet_train_method}" \
    --lr_unet "${lr_unet}" \
    --proto_percentile "${percentile}" \
    --precomputed_proto_path "${PRECOMPUTED_PROTO_PATH}" \
    --save_dir "${ckpt_path}" \
    --batch_size 16
    # --extra_feature_idxs "${EXTRA_FEATURE_DIXS}" \
    # --manual_feature_bank_path "sae-activations/nudity/${SAE_NAME}/manual_feature_bank_${HOOK_NAME}.pt"

  echo "[GPU $gpu_id] ✅ 完成训练 $tag"
}

run_evaluation() {
  lr_unet=$1
  iter=$2
  gpu_id=$3
  unet_train_method=$4
  percentile=$5

  tag="${unet_train_method}_lr${lr_unet}_percentile${percentile}_step${iter}"

  save_dir="log/nudity/percentile_${percentile}/${unet_train_method}/lr_${lr_unet}"
  # save_dir="checkpoint/nudity/percentile_${percentile}/${unet_train_method}/lr_${lr_unet}/${EXTRA_FEATURE_DIXS}"
  
  ckpt_path="${save_dir}/ckpt/stage1_erase_nudity/iter_00"

  ckpt_name=$(printf "unet_step_%06d" "$iter")
  unet_ckpt="${ckpt_path}/${ckpt_name}.pt"

  if [[ ! -f "$unet_ckpt" ]]; then
    echo "[ERR] ckpt not found: $unet_ckpt"
    return 1
  fi

  echo "[GPU $gpu_id] >>> Start Evaluation ${tag}"

  CUDA_VISIBLE_DEVICES=$gpu_id python sample2.py \
    --erase_type "nudity" \
    --target_concept "nudity" \
    --contents "nudity" \
    --mode "edit" \
    --num_samples 1 \
    --batch_size 100 \
    --save_root "$save_dir" \
    --edit_ckpt "$unet_ckpt" \
    --start_idx 1000 \
    --end_idx 1500

  CUDA_VISIBLE_DEVICES=$gpu_id python Eval/i2p_cal.py \
    --root_path "${save_dir}/nudity/nudity/edit" \
    --threshold 0.6 \
    --subfolder "${ckpt_name}"

  # CUDA_VISIBLE_DEVICES=$gpu_id python sample_attack.py \
  #   --erase_type "nudity" \
  #   --target_concept "nudity" \
  #   --mode "edit" \
  #   --batch_size 95 \
  #   --attack_method "RAB" \
  #   --edit_method "ours" \
  #   --edit_ckpt "$unet_ckpt" \
  #   --save_root "$save_dir" 

  # CUDA_VISIBLE_DEVICES=$gpu_id python Eval/i2p_cal.py \
  #   --root_path "${save_dir}/attack/RAB/K_16/edit" \
  #   --subfolder "${ckpt_name}" \
  #   --threshold 0.6

  CUDA_VISIBLE_DEVICES=$gpu_id python sample2.py \
    --erase_type "nudity" \
    --target_concept "nudity" \
    --contents "coco" \
    --mode "edit" \
    --num_samples 1 \
    --batch_size 100 \
    --save_root "${save_dir}" \
    --edit_ckpt "${unet_ckpt}"

  CUDA_VISIBLE_DEVICES=$gpu_id python clip_score_cal.py \
    --contents "coco" \
    --root_path "$save_dir" \
    --sub_root "nudity/coco/edit/${ckpt_name}" \
    --pretrained_path "results/coco/nudity/coco/original"

  echo "[GPU $gpu_id] ✅ 完成评估 ${tag}"
}

echo "==================== 阶段 1: 开始训练 ===================="
GPU_IDX=0
PIDS=()

for percentile in "${percentile_list[@]}"; do
  for unet_train_method in "${train_param_groups[@]}"; do
    for lr_unet in "${lr_unet_list[@]}"; do

      gpu_id=${GPUS[$GPU_IDX]}
      GPU_IDX=$(( (GPU_IDX + 1) % NUM_GPUS ))

      run_training "$lr_unet" "$gpu_id" "$unet_train_method" "$percentile" &
      PIDS+=($!)

      if [[ ${#PIDS[@]} -ge $NUM_GPUS ]]; then
        wait -n
        PIDS=( $(jobs -pr) )
      fi

    done
  done
done

wait
echo "✅ 所有训练任务完成。"

echo "==================== 阶段 2: 开始评估 ===================="
GPU_IDX=0
PIDS=()

for percentile in "${percentile_list[@]}"; do
  for unet_train_method in "${train_param_groups[@]}"; do
    for lr_unet in "${lr_unet_list[@]}"; do
      for iter in "${iter_list[@]}"; do

        gpu_id=${GPUS[$GPU_IDX]}
        GPU_IDX=$(( (GPU_IDX + 1) % NUM_GPUS ))

        run_evaluation "$lr_unet" "$iter" "$gpu_id" "$unet_train_method" "$percentile" &
        PIDS+=($!)

        if [[ ${#PIDS[@]} -ge $NUM_GPUS ]]; then
          wait -n
          PIDS=( $(jobs -pr) )
        fi

      done
    done
  done
done

wait
echo "✅ 所有评估任务完成。"



  # CUDA_VISIBLE_DEVICES=0 python sample2.py \
  #   --erase_type "nudity" \
  #   --target_concept "nudity" \
  #   --contents "nudity" \
  #   --mode "edit" \
  #   --num_samples 1 \
  #   --batch_size 100 \
  #   --save_root "/ZhangJinHaoAI2022/jiangman/PEAK/log/nudity/percentile_99.99/esd-x/lr_2e-5" \
  #   --edit_ckpt "/ZhangJinHaoAI2022/jiangman/PEAK/log/nudity/percentile_99.99/esd-x/lr_2e-5/ckpt/stage1_erase_nudity/iter_00/unet_step_002000.pt" \
  #   --start_idx 1000 \
  #   --end_idx 1500


    # CUDA_VISIBLE_DEVICES=0 python Eval/i2p_cal.py \
    # --root_path "/ZhangJinHaoAI2022/jiangman/PEAK/log/nudity/percentile_99.99/esd-x/lr_2e-5/nudity/nudity/edit" \
    # --subfolder "unet_step_002000" \
    # --threshold 0.6