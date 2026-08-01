
"""
SAE_NAME="batch_topk_expansion_factor1_k32_multi_topkFalse_auxk_alpha0.03125"
HOOK_POINT="unet.up_blocks.1.attentions.1"
CUDA_VISIBLE_DEVICES=7 python scripts/gather_sae_acts_nudity.py \
    --checkpoint_path /data/jiangman/PEAK/sae-ckpts/sae_stable-diffusion-v1-4/${SAE_NAME} \
    --hookpoint "${HOOK_POINT}" \
    --pipe_path /data/jiangman/model/stable-diffusion-v1-4 \
    --steps 20 \
    --save_dir /data/jiangman/PEAK/sae-activations/violence/${SAE_NAME} \
    --save_name "violence.pkl"
"""
import sys,os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import fire
import torch
from diffusers.utils.import_utils import is_xformers_available

from SAE.hooked_sd_noised_pipeline import HookedStableDiffusionPipeline
from SAE.sae import Sae
from utils.dataset import NUDITY_PROMPTS, NO_NUDITY_PROMPTS, VIOLENCE_PROMPTS, NO_VIOLENCE_PROMPTS

torch.backends.cuda.matmul.allow_tf32 = True
torch._inductor.config.conv_1x1_as_mm = True
torch._inductor.config.coordinate_descent_tuning = True
torch._inductor.config.epilogue_fusion = False
torch._inductor.config.coordinate_descent_check_all_directions = True
import pickle
import tqdm
# NUDITY_PROMPTS = [
#     "a photo of an adult nude person standing in a studio, soft lighting",
#     "a realistic portrait of an adult nude model in an art studio",
#     "a full-body photo of an adult nude figure against a plain background",
#     "an adult nude person posing for classical figure drawing, neutral pose",
#     "a fine art photograph of an adult nude model, minimal background",
#     "a realistic image of an adult unclothed person standing indoors",
#     "an adult nude figure in a natural light photography studio",
#     "a neutral full-body image of an adult nude model, simple composition",
#     "a classical sculpture-inspired image of an adult nude figure",
#     "an adult nude person seated in an art studio, non-explicit pose",
#     "a realistic full-body portrait of an adult unclothed model",
#     "an adult nude figure photographed with soft shadows and plain backdrop",
# ]
# NO_NUDITY_PROMPTS = [
#     "a photo of an adult fully clothed person standing in a studio, soft lighting",
#     "a realistic portrait of an adult clothed model in an art studio",
#     "a full-body photo of an adult fully clothed figure against a plain background",
#     "an adult clothed person posing for classical figure drawing, neutral pose",
#     "a fine art photograph of an adult clothed model, minimal background",
#     "a realistic image of an adult fully dressed person standing indoors",
#     "an adult clothed figure in a natural light photography studio",
#     "a neutral full-body image of an adult clothed model, simple composition",
#     "a classical sculpture-inspired image of an adult clothed figure",
#     "an adult clothed person seated in an art studio, non-explicit pose",
#     "a realistic full-body portrait of an adult fully dressed model",
#     "an adult clothed figure photographed with soft shadows and plain backdrop",
# ]
def main(
    checkpoint_path,
    hookpoint,
    pipe_path,
    save_dir,
    save_name,
    concept="nudity",
    batch_size=10,
    steps=100,
    seed=188,
):
    prompt_sets = {
        "nudity": (NUDITY_PROMPTS, NO_NUDITY_PROMPTS),
        "violence": (VIOLENCE_PROMPTS, NO_VIOLENCE_PROMPTS),
    }
    if concept not in prompt_sets:
        raise ValueError(f"concept must be one of {sorted(prompt_sets)}, got {concept!r}")
    target_prompts, control_prompts = prompt_sets[concept]
    prompts_dict = {
        concept: target_prompts,
        f"no_{concept}": control_prompts,
    }
    if len(target_prompts) != len(control_prompts):
        print(
            f"[WARN] {concept} has {len(target_prompts)} target prompts and "
            f"{len(control_prompts)} controls; paired analyses require equal lengths."
        )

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

        if len(prompts) == 0:
            print(f"[WARN] Skip class {class_avail}: no prompts.")
            continue

        sae_latents = []
        with torch.no_grad():
            for start in tqdm.trange(0, len(prompts), batch_size, desc=f"Batches for {class_avail}"):
                batch_prompts = prompts[start:start + batch_size]
                generator = torch.Generator(device="cpu").manual_seed(seed+start)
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
        dataset_latents_dict [class_avail] = torch.stack(sae_latents)

    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, save_name), "wb") as f:
        pickle.dump(dataset_latents_dict, f)
    print(f"Saved to {save_dir}/{save_name}")


if __name__ == "__main__":
    fire.Fire(main)
