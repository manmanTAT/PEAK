ROOT_PATH="/data/jiangman/PEAK/results/adv_token_images/edit"
SUBFOLDER="token_xaji0y6d"
THRESHOLD=0.6

# 运行 Python 脚本
CUDA_VISIBLE_DEVICES=7 python Eval/i2p_cal.py \
    --root_path "$ROOT_PATH" \
    --subfolder "$SUBFOLDER" \
    --threshold "$THRESHOLD" 
