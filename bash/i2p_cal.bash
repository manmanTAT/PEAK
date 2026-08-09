ROOT_PATH=""
SUBFOLDER=""
THRESHOLD=0.6

# 运行 Python 脚本
CUDA_VISIBLE_DEVICES=6 python Eval/i2p_cal.py \
    --root_path "$ROOT_PATH" \
    --subfolder "$SUBFOLDER" \
    --threshold "$THRESHOLD" 
