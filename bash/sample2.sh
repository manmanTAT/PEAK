# pretrain i2p
CUDA_VISIBLE_DEVICES=4 python sample2.py \
    --erase_type "nudity" \
    --target_concept "nudity" \
    --contents "nudity" \
    --mode "original" \
    --num_samples 1 --batch_size 1 \
    --save_root "results/i2p" 

# pretrain coco 1000
CUDA_VISIBLE_DEVICES=2 python sample2.py \
    --erase_type "nudity" \
    --target_concept "nudity" \
    --contents "coco" \
    --mode "original" \
    --num_samples 1 --batch_size 100 \
    --save_root "results/coco" 

# edit i2p
CUDA_VISIBLE_DEVICES=7 python sample2.py \
    --erase_type "nudity" \
    --target_concept "nudity" \
    --contents "nudity" \
    --mode "edit" \
    --num_samples 1 --batch_size 1 \
    --start_idx 4700 --end_idx 4703 \
    --save_root ""\
    --edit_ckpt ""

# edit coco 1000
CUDA_VISIBLE_DEVICES=1 python sample2.py \
    --erase_type "nudity" \
    --target_concept "nudity" \
    --contents "coco" \
    --mode "edit" \
    --num_samples 1 --batch_size 50 \
    --save_root ""\
    --edit_ckpt ""
    
# FID CS
CUDA_VISIBLE_DEVICES=2 python clip_score_cal.py \
    --contents "coco" \
    --root_path "" \
    --sub_root "final" \
    --pretrained_path ""

    