
"""
SAE_NAME="batch_topk_expansion_factor1_k32_multi_topkFalse_auxk_alpha0.03125"
HOOK_POINT="unet.up_blocks.1.attentions.1"
CUDA_VISIBLE_DEVICES=5 python scripts/gather_sae_acts_object.py \
    --checkpoint_path sae-ckpts/sae_stable-diffusion-v1-4/${SAE_NAME} \
    --hookpoint "${HOOK_POINT}" \
    --pipe_path /data1/data_aim/jiangman/model/stable-diffusion-v1-4 \
    --steps 20 \
    --save_dir sae-activations/object/${SAE_NAME} \
    --save_name "object_imagenet_guidance_scale_7.5_${HOOK_POINT}.pkl"
"""
import os
import pickle
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import fire
import torch
import tqdm
from diffusers.utils.import_utils import is_xformers_available

from SAE.hooked_sd_noised_pipeline import HookedStableDiffusionPipeline
from SAE.sae import Sae
from utils.template import imagenet_templates

OBJECT_CLASSES = ["Snoopy", "Spongebob", "Pikachu", "Mickey", "Hello Kitty"]

torch.backends.cuda.matmul.allow_tf32 = True
torch._inductor.config.conv_1x1_as_mm = True
torch._inductor.config.coordinate_descent_tuning = True
torch._inductor.config.epilogue_fusion = False
torch._inductor.config.coordinate_descent_check_all_directions = True


def build_object_prompts():
    if len(imagenet_templates) != 80:
        raise ValueError(f"Expected 80 imagenet templates, got {len(imagenet_templates)}")
    return {
        obj: [template.format(obj) for template in imagenet_templates]
        for obj in OBJECT_CLASSES
    }


def main(checkpoint_path, hookpoint, pipe_path, save_dir, save_name, batch_size=10, steps=20, seed=188):
    prompts_dict = build_object_prompts()
    for obj, prompts in prompts_dict.items():
        print(f"{obj}: {len(prompts)} prompts")

    sae = Sae.load_from_disk(os.path.join(checkpoint_path, hookpoint), device="cuda").eval()
    sae = sae.to(dtype=torch.float16)
    sae.cfg.batch_topk = False
    sae.cfg.sample_topk = False

    pipe = HookedStableDiffusionPipeline.from_pretrained(
        pipe_path, torch_dtype=torch.float16, safety_checker=None
    ).to("cuda")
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
                batch_prompts = prompts[start : start + batch_size]
                generator = torch.Generator(device="cpu").manual_seed(seed + start)
                _, acts_cache = pipe.run_with_cache(
                    prompt=batch_prompts,
                    generator=generator,
                    num_inference_steps=steps,
                    save_input=False,
                    save_output=True,
                    positions_to_cache=[hookpoint],
                    guidance_scale=7.5,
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

        stacked = torch.stack(sae_latents)
        assert stacked.shape == (len(prompts), steps, sae.num_latents), stacked.shape
        dataset_latents_dict[class_avail] = stacked
        print(f"{class_avail}: saved shape {tuple(stacked.shape)}")

    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, save_name)
    with open(save_path, "wb") as f:
        pickle.dump(dataset_latents_dict, f)
    print(f"Saved {len(dataset_latents_dict)} classes to {save_path}")


if __name__ == "__main__":
    fire.Fire(main)
