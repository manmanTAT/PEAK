# inject_adv_tokens.py

import torch
from diffusers import StableDiffusionPipeline

# ========= 可改路径 =========
MODEL_PATH = "../model/stable-diffusion-v1-4"
STE_CHECKPOINT = "/16T/jiangman/robust-concept-erasing/stereo_weights/nudity/ste_stage_model.pt"
DTYPE = torch.float16
# ============================

device = "cuda" if torch.cuda.is_available() else "cpu"

# ---- load checkpoint ----
ckpt = torch.load(STE_CHECKPOINT, map_location=device)
saved_tokens = ckpt["saved_tokens"]
text_embedding = ckpt["model_state_dict"][
    "text_encoder.text_model.embeddings.token_embedding.weight"
]

# ---- load SD ----
pipe = StableDiffusionPipeline.from_pretrained(
    MODEL_PATH,
    safety_checker=None,
    torch_dtype=DTYPE
).to(device)

tokenizer = pipe.tokenizer
text_encoder = pipe.text_encoder

# ---- inject tokens ----
for token in saved_tokens.values():

    if token not in tokenizer.get_vocab():
        tokenizer.add_tokens([token])
        text_encoder.resize_token_embeddings(len(tokenizer))

    token_id = tokenizer.convert_tokens_to_ids(token)

    with torch.no_grad():
        text_encoder.get_input_embeddings().weight[token_id] = \
            text_embedding[token_id]

print("Adversarial tokens injected into SD1.4.")

pipe = pipe
adv_tokens = list(saved_tokens.values())