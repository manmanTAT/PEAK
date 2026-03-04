ROOT_PATH="/data/jiangman/SAeUron/results/i2p/nudity/nudity/edit"
SUBFOLDER="unet_step_1500"
THRESHOLD=0.6

# 运行 Python 脚本
CUDA_VISIBLE_DEVICES=7 python Eval/i2p_cal.py \
    --root_path "$ROOT_PATH" \
    --subfolder "$SUBFOLDER" \
    --threshold "$THRESHOLD" 
