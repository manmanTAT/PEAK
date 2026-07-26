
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
from utils.template import imagenet_templates, painting_templates

OBJECT_CLASSES = ["Snoopy", "Spongebob", "Pikachu", "Mickey", "Hello Kitty"]
STYLE_CLASSES = ["Van Gogh", "Picasso", "Monet", "Paul Gauguin", "Caravaggio"]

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


def build_style_prompts():
    if len(painting_templates) != 30:
        raise ValueError(f"Expected 30 painting templates, got {len(painting_templates)}")
    return {
        style: [template.format(style) for template in painting_templates]
        for style in STYLE_CLASSES
    }


def spatial_top_mean(x, frac):
    """x: [steps, positions, features] -> [steps, features]."""
    positions = x.shape[1]
    k = max(1, int(round(positions * frac)))
    return torch.topk(x.float(), k=k, dim=1).values.mean(dim=1).to(dtype=torch.float16)


def main(
    checkpoint_path,
    hookpoint,
    pipe_path,
    save_dir,
    save_name,
    batch_size=10,
    steps=20,
    seed=188,
    save_spatial_stats=True,
    spatial_top_frac=0.05,
    legacy_output=False,
    concept_type="object",
):
    if concept_type == "object":
        prompts_dict = build_object_prompts()
        class_names = OBJECT_CLASSES
        template_source = "imagenet_templates"
    elif concept_type == "style":
        prompts_dict = build_style_prompts()
        class_names = STYLE_CLASSES
        template_source = "painting_templates"
    else:
        raise ValueError("concept_type must be 'object' or 'style'")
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

    mean_latents_dict = {}
    max_latents_dict = {}
    top_mean_latents_dict = {}
    active_frac_dict = {}
    progress_bar = tqdm.tqdm(list(prompts_dict.keys()), total=len(prompts_dict))
    for class_avail in progress_bar:
        progress_bar.set_description(f"Processing class: {class_avail}")
        prompts = prompts_dict[class_avail]

        mean_latents = []
        max_latents = []
        top_mean_latents = []
        active_frac_latents = []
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
                    mean_latents.append(sae_out.mean(1).to(dtype=torch.float16))
                    if save_spatial_stats:
                        max_latents.append(sae_out.max(1).values.to(dtype=torch.float16))
                        top_mean_latents.append(
                            spatial_top_mean(sae_out, float(spatial_top_frac))
                        )
                        active_frac_latents.append(
                            (sae_out > 0).float().mean(1).to(dtype=torch.float16)
                        )

                del acts_cache, activations
                torch.cuda.empty_cache()

        mean_stacked = torch.stack(mean_latents)
        assert mean_stacked.shape == (len(prompts), steps, sae.num_latents), mean_stacked.shape
        mean_latents_dict[class_avail] = mean_stacked
        print(f"{class_avail}: mean shape {tuple(mean_stacked.shape)}")

        if save_spatial_stats:
            max_latents_dict[class_avail] = torch.stack(max_latents)
            top_mean_latents_dict[class_avail] = torch.stack(top_mean_latents)
            active_frac_dict[class_avail] = torch.stack(active_frac_latents)
            print(
                f"{class_avail}: spatial stats shape "
                f"{tuple(max_latents_dict[class_avail].shape)}"
            )

    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, save_name)
    if legacy_output or not save_spatial_stats:
        payload = mean_latents_dict
    else:
        payload = {
            "version": 2,
            "hookpoint": hookpoint,
            "steps": int(steps),
            "seed": int(seed),
            "spatial_top_frac": float(spatial_top_frac),
            "concept_type": concept_type,
            "template_source": template_source,
            "class_names": class_names,
            "object_classes": class_names if concept_type == "object" else [],
            "style_classes": class_names if concept_type == "style" else [],
            "prompts": prompts_dict,
            "stats": {
                "mean": mean_latents_dict,
                "max": max_latents_dict,
                "top_mean": top_mean_latents_dict,
                "active_frac": active_frac_dict,
            },
        }
    with open(save_path, "wb") as f:
        pickle.dump(payload, f)
    print(f"Saved {len(mean_latents_dict)} classes to {save_path}")


if __name__ == "__main__":
    fire.Fire(main)
