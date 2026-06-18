ROOT_PATH="/data/jiangman/PEAK/ckpts/text_embedding_extrap/5e-5/esd-x_ef1_pre0.01_alpha0.2_500/attack/RAB/K_16/edit"
SUBFOLDER="unet_step_000500"
THRESHOLD=0.6

# 运行 Python 脚本
CUDA_VISIBLE_DEVICES=0 python Eval/i2p_cal.py \
    --root_path "$ROOT_PATH" \
    --subfolder "$SUBFOLDER" \
    --threshold "$THRESHOLD" 
