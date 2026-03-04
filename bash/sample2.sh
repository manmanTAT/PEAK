# contents：与加载什么数据集有关

# 采样微调模型 i2p (end_idx - start_idx)张
CUDA_VISIBLE_DEVICES=1 python sample2.py \
    --erase_type "nudity" \
    --target_concept "nudity" \
    --contents "nudity" \
    --mode "edit" \
    --num_samples 1 --batch_size 100 \
    --save_root "results/i2p"\
    --edit_ckpt "checkpoints/prompt_only_sae_guided/unet_step_2000.pth" \
    --start_idx 1000 \
    --end_idx 1500

# 采样预训练 i2p
CUDA_VISIBLE_DEVICES=0 python sample2.py \
    --erase_type "nudity" \
    --target_concept "nudity" \
    --contents "nudity" \
    --mode "original" \
    --num_samples 1 --batch_size 10 \
    --save_root "data/I2P" 

# 采样预训练 coco 1000 张
CUDA_VISIBLE_DEVICES=0 python sample2.py \
    --erase_type "nudity" \
    --target_concept "nudity" \
    --contents "coco" \
    --mode "original" \
    --num_samples 1 --batch_size 10 \
    --save_root "data/COCO" 

# 采样微调模型 coco 1000 张
CUDA_VISIBLE_DEVICES=2 python sample2.py \
    --erase_type "nudity" \
    --target_concept "nudity" \
    --contents "coco" \
    --mode "edit" \
    --num_samples 1 --batch_size 100 \
    --save_root "results/coco" \
    --edit_ckpt "checkpoints/prompt_only_sae_guided/unet_step_500.pth" 


# FID CS
CUDA_VISIBLE_DEVICES=7 python clip_score_cal.py \
    --contents "coco" \
    --root_path "baselines/data/UCE/COCO/nudity/coco/edit" \
    --sub_root "i2p" \
    --pretrained_path "data/COCO/nudity/coco_real/1000_512"

CUDA_VISIBLE_DEVICES=7 python clip_score_cal.py \
    --contents "coco" \
    --root_path "results/coco/nudity/coco/edit" \
    --sub_root "unet_step_500" \
    --pretrained_path "/data/jiangman/SAECE/data/COCO/nudity/coco/1000"

CUDA_VISIBLE_DEVICES=2 python clip_score_cal.py \
    --contents "style" \
    --root_path "/data/jiangman/SAECE/logs/SAECE_instance/lr_unet2e-5_lr_sae1e-5/instance/Snoopy" \
    --sub_root "edit" \
    --pretrained_path "/data/jiangman/SAECE/data/instance/Snoopy_Mickey_Spongebob"