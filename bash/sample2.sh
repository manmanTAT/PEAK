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
CUDA_VISIBLE_DEVICES=5 python sample2.py \
    --erase_type "nudity" \
    --target_concept "nudity" \
    --contents "nudity" \
    --mode "edit" \
    --num_samples 1 --batch_size 1 \
    --save_root "results/i2p/ef1/manual_features/608_1138_859/esd-x/lr2e-5/pre0.1/top_0.05"\
    --edit_ckpt "/data1/data_aim/jiangman/PEAK/ckpts/ef1/manual_features/608_1138_859/esd-x/lr2e-5/pre0.1/top_0.05/unet_step_001500.pt"

# 采样微调模型 coco 1000 张
CUDA_VISIBLE_DEVICES=4 python sample2.py \
    --erase_type "nudity" \
    --target_concept "nudity" \
    --contents "coco" \
    --mode "edit" \
    --num_samples 1 --batch_size 100 \
    --save_root "results/coco/ef1/manual_features/608_1138_859/esd-x/lr2e-5/pre0.1/top_0.05"\
    --edit_ckpt "/data1/data_aim/jiangman/PEAK/ckpts/ef1/manual_features/608_1138_859/esd-x/lr2e-5/pre0.1/top_0.05/unet_step_001500.pt"

# FID CS
CUDA_VISIBLE_DEVICES=4 python clip_score_cal.py \
    --contents "coco" \
    --root_path "results/coco/ef1/manual_features/608_1138_859/esd-x/lr2e-5/pre0.1/top_0.05/nudity/coco/edit" \
    --sub_root "unet_step_001500" \
    --pretrained_path "/data1/data_aim/jiangman/PEAK/results/coco/nudity/coco/original"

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
    