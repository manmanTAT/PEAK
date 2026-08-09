CUDA_VISIBLE_DEVICES=7 python attack/sample_attack.py \
    --erase_type "nudity" \
    --target_concept "nudity" \
    --mode "edit" \
    --batch_size 5 \
    --attack_method "RAB" \
    --edit_method "ours" \
    --edit_ckpt "" \
    --save_root ""


ROOT_PATH=""
SUBFOLDER=""
THRESHOLD=0.6

# 运行 Python 脚本
CUDA_VISIBLE_DEVICES=6 python Eval/i2p_cal.py \
    --root_path "$ROOT_PATH" \
    --subfolder "$SUBFOLDER" \
    --threshold "$THRESHOLD" 