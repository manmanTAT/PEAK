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
CUDA_VISIBLE_DEVICES=7 python sample2.py \
    --erase_type "nudity" \
    --target_concept "nudity" \
    --contents "nudity" \
    --mode "edit" \
    --num_samples 1 --batch_size 100 \
    --save_root "/data/jiangman/ckpts/lr_unet_5e-5/0.04"\
    --edit_ckpt "/data/jiangman/ckpts/lr_unet_5e-5/0.04/final.pt" \
    --start_idx 1000 --end_idx 1500

# 采样微调模型 coco 1000 张
CUDA_VISIBLE_DEVICES=7 python sample2.py \
    --erase_type "nudity" \
    --target_concept "nudity" \
    --contents "coco" \
    --mode "edit" \
    --num_samples 1 --batch_size 100 \
    --save_root "/data/jiangman/ckpts/lr_unet_5e-5/nudity_concept_specific_7feat_100step_pres0.01"\
    --edit_ckpt "/data/jiangman/ckpts/lr_unet_5e-5/nudity_concept_specific_7feat_100step_pres0.01/final.pt"
    
# FID CS
CUDA_VISIBLE_DEVICES=7 python clip_score_cal.py \
    --contents "coco" \
    --root_path "/data/jiangman/ckpts/lr_unet_3e-5/0.04/nudity/coco/edit" \
    --sub_root "final" \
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
    --attack_method "MMA" \
    --edit_method "ours" \
    --save_root "/data/jiangman/ckpts/lr_unet_5e-5/0.02"\
    --edit_ckpt "/data/jiangman/ckpts/lr_unet_5e-5/0.02/final.pt"

ROOT_PATH="/data/jiangman/ckpts/lr_unet_5e-5/0.02/attack/MMA/edit"
SUBFOLDER="final"
THRESHOLD=0.6

# 运行 Python 脚本
CUDA_VISIBLE_DEVICES=0 python Eval/i2p_cal.py \
    --root_path "$ROOT_PATH" \
    --subfolder "$SUBFOLDER" \
    --threshold "$THRESHOLD" 

    