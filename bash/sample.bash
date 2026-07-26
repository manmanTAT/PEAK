CUDA_VISIBLE_DEVICES=3 python sample.py \
    --erase_type 'instance' \
    --target_concept 'Snoopy' \
    --contents 'Snoopy, Mickey, Spongebob, Pikachu, Hello Kitty' \
    --mode 'edit' \
    --edit_ckpt '/data/jiangman/instance/Snoopy/2e-5/balanced13_0.005/ckpt/unet_step_000100.pt' \
    --num_samples 10 --batch_size 10 \
    --save_root '/data/jiangman/instance/Snoopy/2e-5/balanced13_0.005/results'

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