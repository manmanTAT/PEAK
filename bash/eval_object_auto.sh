GPUS=(0 1 2 3)
NUM_GPUS=${#GPUS[@]}
GPU_IDX=0

PIDS=()

train_param_groups=(
  # "esd-x"
  "esd-u"
  # "esd-all"
  # "esd-x-strict"
)

lr_unet_list=(
  "6e-5"
)

lambda_preserve_list=(
  "0.1" #"0.2" "0.3" "0.4" "0.5"
)
iter_list=(4000)

run_training() {
  lr_unet=$1
  gpu_id=$2
  unet_train_method=$3
  lambda_preserve=$4

  tag="${unet_train_method}_lp${lambda_preserve}_lr${lr_unet}"
  ckpt_path="/data/jiangman/logs/instance/${unet_train_method}/lp_${lambda_preserve}/lr_${lr_unet}/ckpt"

  echo "[GPU $gpu_id] >>> Start Training $tag"


  CUDA_VISIBLE_DEVICES=$gpu_id python scripts/fine_tune_unet.py \
    --sae_dir /data/jiangman/sae-ckpts/object/sae_stable-diffusion-v1-4/batch_topk_expansion_factor32_k32_multi_topkFalse_auxk_alpha0.03125_object_Snoopy_1.0_1.0/step-00050000 \
    --target_concept Snoopy \
    --hook_name unet.up_blocks.1.attentions.1 \
    --unet_train_method $unet_train_method \
    --lr_unet $lr_unet \
    --lambda_preserve $lambda_preserve \
    --save_dir $ckpt_path \
    --batch_size 8 \
    --total_steps 4000 \
    --save_every 100

 echo "[GPU $gpu_id] ✅ 完成训练 $tag"

}

run_evaluation() { 
  lr_unet="$1"
  iter="$2"       
  gpu_id="$3"
  unet_train_method="$4"
  lambda_preserve="$5"

  tag="${unet_train_method}_lp${lambda_preserve}_lr${lr_unet}_step${iter}"

  save_dir="/data/jiangman/logs/instance/${unet_train_method}/lp_${lambda_preserve}/lr_${lr_unet}"
  ckpt_path="${save_dir}/ckpt"

  ckpt_name="unet_step_${iter}"
  unet_ckpt="${ckpt_path}/${ckpt_name}.pth"
  
  if [[ ! -f "$unet_ckpt" ]]; then
    echo "[ERR] ckpt not found: $unet_ckpt"
    return 1
  fi

  echo "[GPU $gpu_id] >>> Start Evaluation ${tag} @ iter ${iter}"

  # CUDA_VISIBLE_DEVICES=$gpu_id python sample.py \
  #   --erase_type 'instance' \
  #   --target_concept 'Snoopy' \
  #   --contents 'Snoopy, Mickey, Spongebob, Pikachu, Hello Kitty' \
  #   --mode 'edit' \
  #   --edit_ckpt "$unet_ckpt" \
  #   --num_samples 10 --batch_size 10 \
  #   --save_root "$save_dir"
     #Snoopy, Mickey, Spongebob, Pikachu, Hello Kitty

  CUDA_VISIBLE_DEVICES=$gpu_id python clip_score_cal.py \
    --contents "instance" \
    --root_path "${save_dir}/Snoopy/Snoopy/edit" \
    --sub_root "${ckpt_name}" \
    --pretrained_path "/data/jiangman/results/instance/Snoopy/Snoopy/original"

  CUDA_VISIBLE_DEVICES=$gpu_id python clip_score_cal.py \
    --contents "instance" \
    --root_path "${save_dir}/Snoopy/Hello Kitty/edit" \
    --sub_root "${ckpt_name}" \
    --pretrained_path "/data/jiangman/results/instance/Snoopy/Hello Kitty/original"

    CUDA_VISIBLE_DEVICES=$gpu_id python clip_score_cal.py \
    --contents "instance" \
    --root_path "${save_dir}/Snoopy/Mickey/edit" \
    --sub_root "${ckpt_name}" \
    --pretrained_path "/data/jiangman/results/instance/Snoopy/Mickey/original"

  CUDA_VISIBLE_DEVICES=$gpu_id python clip_score_cal.py \
    --contents "instance" \
    --root_path "${save_dir}/Snoopy/Pikachu/edit" \
    --sub_root "${ckpt_name}" \
    --pretrained_path "/data/jiangman/results/instance/Snoopy/Pikachu/original"

  CUDA_VISIBLE_DEVICES=$gpu_id python clip_score_cal.py \
    --contents "instance" \
    --root_path "${save_dir}/Snoopy/Spongebob/edit" \
    --sub_root "${ckpt_name}" \
    --pretrained_path "/data/jiangman/results/instance/Snoopy/Spongebob/original"

#    CUDA_VISIBLE_DEVICES=$gpu_id python sample2.py \
#   --erase_type "nudity" --target_concept "nudity" --contents "coco" \
#   --mode "edit" --num_samples 1 --batch_size 100 \
#   --save_root "${save_dir}" \
#   --edit_ckpt "${unet_ckpt}"

# #  4. (可选) 评估: CLIP Score
#  CUDA_VISIBLE_DEVICES=$gpu_id python clip_score_cal.py \
#   --contents "coco" \
#   --root_path "$save_dir" \
#   --sub_root "nudity/coco/edit/${ckpt_name}" \
#   --pretrained_path "/data/jiangman/results/coco/nudity/coco/original"


  echo "[GPU $gpu_id] ✅ 完成评估 ${tag} @ iter ${iter}"
}

# echo "==================== 阶段 1: 开始训练  ===================="
# GPU_IDX=0 # 重置 GPU 索引
# PIDS=()

# for unet_train_method in "${train_param_groups[@]}"; do
#   for lr_unet in "${lr_unet_list[@]}"; do
#     for lambda_preserve in "${lambda_preserve_list[@]}"; do

#       gpu_id=${GPUS[$GPU_IDX]}
#       GPU_IDX=$(( (GPU_IDX + 1) % NUM_GPUS ))

#       run_training "$lr_unet" "$gpu_id" "$unet_train_method" "$lambda_preserve" &
#       PIDS+=($!)

#       # 控制并发：达到 GPU 数就等一个结束
#       if [[ ${#PIDS[@]} -ge $NUM_GPUS ]]; then
#         wait -n
#         PIDS=( $(jobs -pr) )  # 只保留仍在跑的 pid
#       fi

#     done
#   done
# done

# wait
# echo "✅ 所有训练任务完成。"

echo "==================== 阶段 2: 开始评估 ===================="
GPU_IDX=0
PIDS=()

for unet_train_method in "${train_param_groups[@]}"; do
  for lr_unet in "${lr_unet_list[@]}"; do
    for lambda_preserve in "${lambda_preserve_list[@]}"; do
      for iter in "${iter_list[@]}"; do

        gpu_id=${GPUS[$GPU_IDX]}
        GPU_IDX=$(( (GPU_IDX + 1) % NUM_GPUS ))

        run_evaluation "$lr_unet" "$iter" "$gpu_id" "$unet_train_method" "$lambda_preserve" &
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