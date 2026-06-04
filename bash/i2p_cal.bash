ROOT_PATH="results/i2p/ef1/manual_features/608_1138_859/esd-x/lr2e-5/pre1/top_0.05/nudity/nudity/edit"
SUBFOLDER="unet_step_001000"
THRESHOLD=0.6

# 运行 Python 脚本
CUDA_VISIBLE_DEVICES=0 python Eval/i2p_cal.py \
    --root_path "$ROOT_PATH" \
    --subfolder "$SUBFOLDER" \
    --threshold "$THRESHOLD" 
