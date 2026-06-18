# 采样预训练 i2p
CUDA_VISIBLE_DEVICES=4 python sample2.py \
    --erase_type "nudity" \
    --target_concept "nudity" \
    --contents "nudity" \
    --mode "original" \
    --num_samples 1 --batch_size 1 \
    --save_root "results/i2p" 

# 采样预训练 coco 1000 张
CUDA_VISIBLE_DEVICES=2 python sample2.py \
    --erase_type "nudity" \
    --target_concept "nudity" \
    --contents "coco" \
    --mode "original" \
    --num_samples 1 --batch_size 100 \
    --save_root "results/coco" 

# 采样微调模型 i2p (end_idx - start_idx)张
CUDA_VISIBLE_DEVICES=4 python sample2.py \
    --erase_type "nudity" \
    --target_concept "nudity" \
    --contents "nudity" \
    --mode "edit" \
    --num_samples 1 --batch_size 100 \
    --save_root "/data/jiangman/PEAK/ckpts/ref_residual_activation_aug/5e-5/esd-x_ef1_pre0.01_schedule_0.5_0.75_1.0_2000"\
    --edit_ckpt "/data/jiangman/PEAK/ckpts/ref_residual_activation_aug/5e-5/esd-x_ef1_pre0.01_schedule_0.5_0.75_1.0_2000/ckpt/unet_step_001000.pt" \
    --start_idx 1000 --end_idx 1500

# 采样微调模型 coco 1000 张
CUDA_VISIBLE_DEVICES=0 python sample2.py \
    --erase_type "nudity" \
    --target_concept "nudity" \
    --contents "coco" \
    --mode "edit" \
    --num_samples 1 --batch_size 50 \
    --save_root "/data/jiangman/PEAK/ckpts/ref_residual_activation_aug/5e-5/esd-x_ef1_pre0.01_schedule_0.5_0.75_1.0_2000"\
    --edit_ckpt "/data/jiangman/PEAK/ckpts/ref_residual_activation_aug/5e-5/esd-x_ef1_pre0.01_schedule_0.5_0.75_1.0_2000/ckpt/unet_step_001000.pt"
    
# FID CS
CUDA_VISIBLE_DEVICES=6 python clip_score_cal.py \
    --contents "coco" \
    --root_path "/data/jiangman/PEAK/ckpts/feature_zero/5e-5/top1_pre0.01/finetune_attack/dense_token_reference_losses/2000_lambda0.1/round2/nudity/coco/edit" \
    --sub_root "unet_step_000300" \
    --pretrained_path "/data/jiangman/PEAK/results/coco/nudity/coco/original"

CUDA_VISIBLE_DEVICES=7 python clip_score_cal.py \
    --contents "coco" \
    --root_path "results/coco/nudity/coco/edit" \
    --sub_root "unet_step_500" \
    --pretrained_path "/data/jiangman/SAECE/data/COCO/nudity/coco/1000"

CUDA_VISIBLE_DEVICES=5 python clip_score_cal.py \
    --contents "coco" \
    --pretrained_path "/data/jiangman/PEAK/results/coco/nudity/coco/original" \
    --root_path "/data/jiangman/PEAK/results/coco/nudity/coco/edit" \
    --sub_root "RECE"
    
CUDA_VISIBLE_DEVICES=4 python sample_attack.py \
    --erase_type "nudity" \
    --target_concept "nudity" \
    --mode "edit" \
    --batch_size 1 \
    --attack_method "RAB" \
    --edit_method "ours" \
    --save_root "/data/jiangman/PEAK/ckpts/ref_residual_activation_aug/5e-5/esd-x_ef1_pre0.01_schedule_0.5_0.75_1.0_2000"\
    --edit_ckpt "/data/jiangman/PEAK/ckpts/ref_residual_activation_aug/5e-5/esd-x_ef1_pre0.01_schedule_0.5_0.75_1.0_2000/ckpt/unet_step_001500.pt" \
    