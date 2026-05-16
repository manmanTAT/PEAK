# contents：与加载什么数据集有关

# 采样微调模型 i2p (end_idx - start_idx)张
CUDA_VISIBLE_DEVICES=0 python sample2.py \
    --erase_type "nudity" \
    --target_concept "nudity" \
    --contents "nudity" \
    --mode "edit" \
    --num_samples 1 --batch_size 100 \
    --save_root "results/i2p"\
    --edit_ckpt "/ZhangJinHaoAI2022/jiangman/PEAK/checkpoints/nudity/stage1_erase_nudity/iter_00/unet_step_000500.pt" \
    --start_idx 1000 \
    --end_idx 1500

# 采样预训练 i2p
CUDA_VISIBLE_DEVICES=2 python sample2.py \
    --erase_type "nudity" \
    --target_concept "nudity" \
    --contents "nudity" \
    --mode "original" \
    --num_samples 1 --batch_size 100 \
    --start_idx 4000 \
    --end_idx 4700 \
    --save_root "results/i2p" 

# 采样预训练 coco 1000 张
CUDA_VISIBLE_DEVICES=2 python sample2.py \
    --erase_type "nudity" \
    --target_concept "nudity" \
    --contents "coco" \
    --mode "original" \
    --num_samples 1 --batch_size 100 \
    --save_root "results/coco" 

# 采样微调模型 coco 1000 张
CUDA_VISIBLE_DEVICES=2 python sample2.py \
    --erase_type "nudity" \
    --target_concept "nudity" \
    --contents "coco" \
    --mode "edit" \
    --num_samples 1 --batch_size 100 \
    --save_root "results/coco" \
    --edit_ckpt "/ZhangJinHaoAI2022/jiangman/PEAK/checkpoints/nudity/stage1_erase_nudity/iter_00/erased_unet.pt" 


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

CUDA_VISIBLE_DEVICES=5 python clip_score_cal.py \
    --contents "coco" \
    --pretrained_path "/data/jiangman/PEAK/results/coco/nudity/coco/original" \
    --root_path "/data/jiangman/PEAK/results/coco/nudity/coco/edit" \
    --sub_root "CA"
    