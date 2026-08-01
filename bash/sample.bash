CUDA_VISIBLE_DEVICES=7 python sample.py \
    --erase_type 'instance' \
    --contents 'Hello Kitty' \
    --mode 'edit' \
    --target_concept 'Mario' \
    --save_root '/data/jiangman/PEAK/ckpts/instance/Mario/2e-5/0.1/results' \
    --num_samples 10 --batch_size 10 \
    --edit_ckpt '/data/jiangman/PEAK/ckpts/instance/Mario/2e-5/0.1/ckpt/final.pt' \


    # Snoopy, Mickey, Spongebob, Pikachu, Hello Kitty
TGT="Snoopy"
OBJ="Snoopy"
CUDA_VISIBLE_DEVICES=6 python clip_score_cal.py \
    --contents 'object' \
    --root_path "/data/jiangman/instance_ckpt/1/2e-5/${TGT}/${OBJ}/edit" \
    --sub_root "final" \
    --pretrained_path "/data/jiangman/PEAK/results/instance/Snoopy/${OBJ}/original"


CUDA_VISIBLE_DEVICES=7 python sample.py \
    --erase_type 'style' \
    --target_concept 'Van Gogh' \
    --contents 'Van Gogh, Caravaggio, Monet, Paul Gauguin, Picasso' \
    --mode 'edit' \
    --edit_ckpt '/data/jiangman/PEAK/baselines/stereo/ckpt/VanGogh.pt' \
    --num_samples 10 --batch_size 10 \
    --save_root '/data/jiangman/PEAK/results/style'

    # Van Gogh, Caravaggio, Monet, Paul Gauguin, Picasso