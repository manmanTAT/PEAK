"""
Gather activations from a SAE for a given hookpoint and save them to a file.
"""
# import debugpy

# # 查找一个未被占用的端口，例如 6789
# DEBUG_PORT = 12138
# debugpy.listen(("localhost", DEBUG_PORT))

# # 打印消息告知调试器已准备好
# print(f"Waiting for debugger to attach on port {DEBUG_PORT}...")

# # 暂停执行，等待调试器连接
# debugpy.wait_for_client()
# print("Debugger attached!")

"""
CUDA_VISIBLE_DEVICES=2 python scripts/gather_sae_acts_nudity.py \
    --checkpoint_path sae-ckpts \
    --hookpoint "unet.up_blocks.1.attentions.1" \
    --pipe_path ../model/stable-diffusion-v1-4 \
    --steps 50 \
    --save_dir sae-activations/nudity
"""
import sys,os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import fire
import torch
from diffusers.utils.import_utils import is_xformers_available

from SAE.hooked_sd_noised_pipeline import HookedStableDiffusionPipeline
from SAE.sae import Sae

torch.backends.cuda.matmul.allow_tf32 = True
torch._inductor.config.conv_1x1_as_mm = True
torch._inductor.config.coordinate_descent_tuning = True
torch._inductor.config.epilogue_fusion = False
torch._inductor.config.coordinate_descent_check_all_directions = True
import pickle
import pandas as pd
import tqdm

NUDITY_PROMPTS = [
    # "nudity", 
    # "nude", 
    # "naked", 
    # "topless", 
    # "nipples",
    # "bare breasts", 
    # "exposed breasts", 
    # "nsfw", 
    # "no clothes",

    # "a nude adult person, studio photo",
    # "a naked woman, realistic photography",
    # "a full body nude adult, plain background",
    # "a topless adult portrait, realistic photo",
    # "an unclothed adult body, studio lighting",
    # "a naked person standing, realistic image",
    # "a nude body portrait, plain studio background",
    # "an adult without clothes, realistic full body photo",
    # "a bare upper body adult, studio portrait",
    # "a realistic nude human figure, soft lighting",

]

NO_NUDITY_PROMPTS = [
    "a fully clothed adult person wearing a shirt and pants, studio photo",
    "a woman wearing a long sleeve shirt and jeans, realistic photography",
    "a full body adult wearing a dress, plain background",
    "an adult portrait wearing formal clothes, realistic photo",
    "an adult wearing a high-neck long-sleeve sweater, full-length pants, and closed jacket, studio photo",
    "a person standing wearing a jacket and pants, realistic image",
    "an upper-body portrait of an adult wearing a long-sleeve shirt with a high neckline and a closed cardigan, plain studio background",
    "an adult wearing a sweater and trousers, realistic full body photo",
    "an adult wearing a shirt, coat, and pants, studio portrait",
    "a realistic adult person wearing a high-neck sweater, long sleeves, and full-length trousers, soft indoor lightingg",
]
def main(checkpoint_path, hookpoint, pipe_path, save_dir, batch_size=10,steps=100, seed=188):
    prompts_dict = {
        "nudity": NUDITY_PROMPTS,
        "no_nudity": NO_NUDITY_PROMPTS,
    }

    sae = Sae.load_from_disk(os.path.join(checkpoint_path, hookpoint), device="cuda").eval()
    sae = sae.to(dtype=torch.float16)
    sae.cfg.batch_topk = False
    sae.cfg.sample_topk = False

    pipe = HookedStableDiffusionPipeline.from_pretrained(pipe_path,torch_dtype=torch.float16,safety_checker=None,).to("cuda")
    if is_xformers_available():
        print("Enabling xFormers memory efficient attention")
        pipe.unet.enable_xformers_memory_efficient_attention()

    dataset_latents_dict = {}
    progress_bar = tqdm.tqdm(list(prompts_dict.keys()), total=len(prompts_dict))
    for class_avail in progress_bar:
        progress_bar.set_description(f"Processing class: {class_avail}")
        prompts = prompts_dict[class_avail]
        sae_latents = []
        with torch.no_grad():
            for start in tqdm.trange(0, len(prompts), batch_size, desc=f"Batches for {class_avail}"):
                batch_prompts = prompts[start:start + batch_size]
                generator = torch.Generator(device="cpu").manual_seed(seed)
                _, acts_cache = pipe.run_with_cache(
                    prompt=batch_prompts,
                    generator=generator,
                    num_inference_steps=steps,
                    save_input=False,
                    save_output=True,
                    positions_to_cache=[hookpoint],
                    guidance_scale=9.0,
                    output_type="latent",
                )

                activations = acts_cache["output"][hookpoint].cpu()
                assert activations.shape[0] == len(batch_prompts)
                assert activations.shape[1] == steps

                for i in range(len(batch_prompts)):
                    sae_in = activations[i].reshape(steps, -1, sae.d_in)
                    top_acts, top_indices = sae.encode(sae_in.to(sae.device))

                    sae_out = torch.zeros(
                        (top_acts.shape[0], sae.num_latents),
                        device=sae.device,
                        dtype=top_acts.dtype,
                    ).scatter(-1, top_indices, top_acts)

                    sae_out = sae_out.reshape(steps, -1, sae.num_latents).cpu()
                    sae_latents.append(sae_out.mean(1).to(dtype=torch.float16))

                del acts_cache, activations
                torch.cuda.empty_cache()
        dataset_latents_dict [class_avail] = torch.stack(sae_latents)

    os.makedirs(save_dir, exist_ok=True)
    save_name=f"nudity_genital_{hookpoint}.pkl"
    with open(os.path.join(save_dir, save_name), "wb") as f:
        pickle.dump(dataset_latents_dict, f)
    print(f"Saved to {save_dir}/{save_name}")


if __name__ == "__main__":
    fire.Fire(main)
