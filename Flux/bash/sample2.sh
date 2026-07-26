
# original 采样（默认 load_mode=offload，加载快、能尽快出图）
CUDA_VISIBLE_DEVICES=0 python Flux/sample2.py \
    --mode original \
    --contents nudity \
    --batch_size 1 \
    --load_mode offload \
    --save_root /data/jiangman/PEAK/Flux/results/i2p \
    --start_idx 1824 --end_idx 4700


# 全 GPU 推理更快，但 transformer 上 GPU 可能要等 10-20 分钟：
# CUDA_VISIBLE_DEVICES=0 python "$SCRIPT" ... --load_mode gpu --batch_size 1

# edit 采样（需 FLUX transformer 微调 ckpt）
CUDA_VISIBLE_DEVICES=6 python Flux/sample2.py \
    --mode edit \
    --contents nudity \
    --batch_size 1 \
    --load_mode offload \
    --edit_ckpt /data/jiangman/PEAK/Flux/ckpts/0.01/2610,2223,139,2282,1901,1244,538,285/transformer_step_000100.safetensors \
    --save_root /data/jiangman/PEAK/Flux/ckpts/0.01/2610,2223,139,2282,1901,1244,538,285/results \
    --start_idx 0 --end_idx 376

CUDA_VISIBLE_DEVICES=1 python Flux/sample2.py \
    --mode edit \
    --contents coco \
    --batch_size 10 \
    --load_mode offload \
    --edit_ckpt /data/jiangman/PEAK/Flux/baselines/ESD/ckpt/esd-nudity-from-nudity-esdx.safetensors \
    --save_root /data/jiangman/PEAK/Flux/baselines/ESD/results

CUDA_VISIBLE_DEVICES=6 python clip_score_cal.py \
    --contents "coco" \
    --root_path "/data/jiangman/PEAK/Flux/baselines/ESD/results/nudity/coco/edit" \
    --sub_root "esd-nudity-from-nudity-esdx" \
    --pretrained_path "/data/jiangman/PEAK/Flux/results/coco/nudity/coco/original"