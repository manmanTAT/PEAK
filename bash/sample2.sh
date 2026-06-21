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
CUDA_VISIBLE_DEVICES=3 python sample2.py \
    --erase_type "nudity" \
    --target_concept "nudity" \
    --contents "nudity" \
    --mode "edit" \
    --num_samples 1 --batch_size 200 \
    --save_root "/data/jiangman/PEAK/ckpts/final/ckpt_bs8_steps500_pres0.05"\
    --edit_ckpt "/data/jiangman/PEAK/ckpts/final/ckpt_bs8_steps500_pres0.05/unet_step_000100.pt" \
    --start_idx 2000 --end_idx 3000

# 采样微调模型 coco 1000 张
CUDA_VISIBLE_DEVICES=7 python sample2.py \
    --erase_type "nudity" \
    --target_concept "nudity" \
    --contents "coco" \
    --mode "edit" \
    --num_samples 1 --batch_size 100 \
    --save_root "/data/jiangman/PEAK/ckpts/feature_swap/5e-5/esd-x_lr5e-5_lambda0.01_bs8_direct1.0_rollout19_nudenet307"\
    --edit_ckpt "/data/jiangman/PEAK/ckpts/feature_swap/5e-5/esd-x_lr5e-5_lambda0.01_bs8_direct1.0_rollout19_nudenet307/unet_step_001000.pt"
    
# FID CS
CUDA_VISIBLE_DEVICES=7 python clip_score_cal.py \
    --contents "coco" \
    --root_path "/data/jiangman/PEAK/ckpts/feature_swap/5e-5/esd-x_lr5e-5_lambda0.01_bs8_direct1.0_rollout19_nudenet307/nudity/coco/edit" \
    --sub_root "unet_step_001000" \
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
    
CUDA_VISIBLE_DEVICES=6 python sample_attack.py \
    --erase_type "nudity" \
    --target_concept "nudity" \
    --mode "edit" \
    --batch_size 1 \
    --attack_method "RAB" \
    --edit_method "ours" \
    --save_root "/data/jiangman/PEAK/ckpts/feature_swap/5e-5/esd-x_lr5e-5_lambda0.01_bs8_direct1.0_rollout19_nudenet307"\
    --edit_ckpt "/data/jiangman/PEAK/ckpts/feature_swap/5e-5/esd-x_lr5e-5_lambda0.01_bs8_direct1.0_rollout19_nudenet307/unet_step_001000.pt"
    