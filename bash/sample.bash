CUDA_VISIBLE_DEVICES=6 python sample.py \
    --erase_type 'instance' \
    --target_concept 'Snoopy' \
    --contents 'Mickey' \
    --mode 'edit' \
    --edit_ckpt '/data/jiangman/instance_ckpt/1/2e-5/ckpt/final.pt' \
    --num_samples 10 --batch_size 10 \
    --save_root '/data/jiangman/instance_ckpt/1/2e-5'

    # Snoopy, Mickey, Spongebob, Pikachu, Hello Kitty
TGT="Snoopy"
OBJ="Snoopy"
CUDA_VISIBLE_DEVICES=6 python clip_score_cal.py \
    --contents 'object' \
    --root_path "/data/jiangman/instance_ckpt/1/2e-5/${TGT}/${OBJ}/edit" \
    --sub_root "final" \
    --pretrained_path "/data/jiangman/PEAK/results/instance/Snoopy/${OBJ}/original"
