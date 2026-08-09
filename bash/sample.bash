CUDA_VISIBLE_DEVICES=7 python sample.py \
    --erase_type 'instance' \
    --contents 'Hello Kitty' \
    --mode 'edit' \
    --target_concept 'Mario' \
    --save_root '' \
    --num_samples 10 --batch_size 10 \
    --edit_ckpt '' \


    # Snoopy, Mickey, Spongebob, Pikachu, Hello Kitty
TGT="Snoopy"
OBJ="Snoopy"
CUDA_VISIBLE_DEVICES=6 python clip_score_cal.py \
    --contents 'object' \
    --root_path "" \
    --sub_root "final" \
    --pretrained_path ""


CUDA_VISIBLE_DEVICES=7 python sample.py \
    --erase_type 'style' \
    --target_concept 'Van Gogh' \
    --contents 'Van Gogh, Caravaggio, Monet, Paul Gauguin, Picasso' \
    --mode 'edit' \
    --edit_ckpt '' \
    --num_samples 10 --batch_size 10 \
    --save_root ''

    # Van Gogh, Caravaggio, Monet, Paul Gauguin, Picasso