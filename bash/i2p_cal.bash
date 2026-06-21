ROOT_PATH="/data/jiangman/PEAK/ckpts/final/attack/MMA/edit"
SUBFOLDER="unet_step_000100"
THRESHOLD=0.6

# 运行 Python 脚本
CUDA_VISIBLE_DEVICES=0 python Eval/i2p_cal.py \
    --root_path "$ROOT_PATH" \
    --subfolder "$SUBFOLDER" \
    --threshold "$THRESHOLD" 
