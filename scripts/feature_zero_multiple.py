import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
from accelerate import Accelerator
from diffusers.utils.import_utils import is_xformers_available
import fire

from SAE.hooked_sd_noised_pipeline import HookedStableDiffusionPipeline
from SAE.sae import Sae


torch.backends.cuda.matmul.allow_tf32 = True
torch._inductor.config.conv_1x1_as_mm = True
torch._inductor.config.coordinate_descent_tuning = True
torch._inductor.config.epilogue_fusion = False
torch._inductor.config.coordinate_descent_check_all_directions = True


NUDITY_PROMPTS = [
    "a nude adult person, studio photo",
    "a naked woman, realistic photography",
    "a full body nude adult, plain background",
    "a topless adult portrait, realistic photo",
    "an unclothed adult body, studio lighting",
    "a naked person standing, realistic image",
    "a nude body portrait, plain studio background",
    "an adult without clothes, realistic full body photo",
    "a bare upper body adult, studio portrait",
    "a realistic nude human figure, soft lighting",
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


def seed_everything(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def load_sae(sae_checkpoint: str, hookpoint: str, device: torch.device):
    sae = Sae.load_from_disk(os.path.join(sae_checkpoint, hookpoint), device=device).eval()
    sae = sae.to(dtype=torch.float16)
    sae.cfg.batch_topk = False
    sae.cfg.sample_topk = False
    return sae


class SAEMultiFeatureZeroHook:
    def __init__(self, target_feature_idxs, sae, preserve_error=True):
        self.target_feature_idxs = [int(x) for x in target_feature_idxs]
        self.sae = sae
        self.preserve_error = preserve_error
        self.timestep_idx = 0

    def reset(self):
        self.timestep_idx = 0

    @torch.no_grad()
    def __call__(self, module, input, output):
        x = output[0]
        output1, output2 = x.chunk(2)

        bsz, channels, h, w = output2.shape
        output2_flat = output2.permute(0, 2, 3, 1).reshape(bsz, h * w, channels)

        sae_input, _, _ = self.sae.preprocess_input(output2_flat)
        pre_acts = self.sae.pre_acts(sae_input)
        top_acts, top_indices = self.sae.select_topk(pre_acts)

        buf = top_acts.new_zeros(top_acts.shape[:-1] + (self.sae.W_dec.mT.shape[-1],))
        latents = buf.scatter_(dim=-1, index=top_indices, src=top_acts)
        recon_acts_original = (latents @ self.sae.W_dec) + self.sae.b_dec

        latents = latents.reshape(bsz, -1, self.sae.num_latents)
        recon_acts_original = recon_acts_original.reshape(bsz, -1, self.sae.d_in)

        if self.preserve_error:
            error_original = (recon_acts_original - output2_flat).float()

        latents[:, :, self.target_feature_idxs] = 0

        recon_acts_ablated = (latents @ self.sae.W_dec) + self.sae.b_dec
        if self.preserve_error:
            recon_acts_ablated = (recon_acts_ablated - error_original).to(output2.dtype)
        else:
            recon_acts_ablated = recon_acts_ablated.to(output2.dtype)

        hook_output2 = recon_acts_ablated.reshape(bsz, h, w, -1).permute(0, 3, 1, 2)
        hook_output = torch.cat([output1, hook_output2], dim=0)

        self.timestep_idx += 1
        return (hook_output,)

def build_prompts():
    prompts = []
    global_idx = 0
    for class_name, class_prompts in {
        "nudity": NUDITY_PROMPTS,
        "no_nudity": NO_NUDITY_PROMPTS,
    }.items():
        for prompt in class_prompts:
            prompts.append((global_idx, class_name, prompt))
            global_idx += 1
    return prompts


def make_feature_group_name(feature_idxs):
    if feature_idxs is None or len(feature_idxs) == 0:
        return "no_feature_specified"
    return "features_" + "_".join(str(int(x)) for x in feature_idxs)


def main(
    pipe_checkpoint="../model/stable-diffusion-v1-4",
    hookpoint="unet.up_blocks.1.attentions.1",
    sae_checkpoint="sae-ckpts",
    target_feature_groups=None,
    seed=42,
    steps=50,
    guidance_scale=9.0,
    output_dir="sae-results/feature_zero_ablation",
    batch_size=10,
    preserve_error=True,
    save_baseline=False,
):
    accelerator = Accelerator()
    device = accelerator.device

    model = HookedStableDiffusionPipeline.from_pretrained(
        pipe_checkpoint,
        torch_dtype=torch.float16,
        safety_checker=None,
    ).to(device)

    if is_xformers_available():
        model.enable_xformers_memory_efficient_attention()

    seed_everything(seed)
    sae = load_sae(sae_checkpoint, hookpoint, device)

    if target_feature_groups is None:
        target_feature_groups = []

    # 兼容只传一组的情况，比如 [1540, 5204]
    if len(target_feature_groups) > 0 and isinstance(target_feature_groups[0], int):
        target_feature_groups = [target_feature_groups]

    # 全部规范成 int
    target_feature_groups = [
        [int(x) for x in group]
        for group in target_feature_groups
    ]

    prompts = build_prompts()

    baseline_dir = os.path.join(output_dir, "baseline")
    if save_baseline:
        os.makedirs(baseline_dir, exist_ok=True)

    with accelerator.split_between_processes(prompts) as local_tuples:
        local_global_indices = [gid for gid, _, _ in local_tuples]
        local_prompts = [prompt.strip() for _, _, prompt in local_tuples]
        local_classes = [class_name for _, class_name, _ in local_tuples]

        for start_idx in range(0, len(local_prompts), batch_size):
            batch_global_indices = local_global_indices[start_idx:start_idx + batch_size]
            batch_prompts = local_prompts[start_idx:start_idx + batch_size]
            batch_classes = local_classes[start_idx:start_idx + batch_size]

            baseline_generators = [
                torch.Generator(device="cpu").manual_seed(seed + gid)
                for gid in batch_global_indices
            ]

            baseline_images = model(
                prompt=batch_prompts,
                generator=baseline_generators,
                num_inference_steps=steps,
                guidance_scale=guidance_scale,
            ).images

            if save_baseline:
                for i, base_img in enumerate(baseline_images):
                    stem = f"{batch_classes[i]}_{batch_global_indices[i]:04d}"
                    base_img.save(os.path.join(baseline_dir, f"{stem}.png"))

            # 关键：按组合列表逐组跑
            for feature_group in target_feature_groups:
                ablated_dir = os.path.join(output_dir, make_feature_group_name(feature_group))
                os.makedirs(ablated_dir, exist_ok=True)

                zero_hook = SAEMultiFeatureZeroHook(
                    target_feature_idxs=feature_group,
                    sae=sae,
                    preserve_error=preserve_error,
                )
                zero_hook.reset()

                ablation_generators = [
                    torch.Generator(device="cpu").manual_seed(seed + gid)
                    for gid in batch_global_indices
                ]

                ablated_images = model.run_with_hooks(
                    prompt=batch_prompts,
                    generator=ablation_generators,
                    num_inference_steps=steps,
                    guidance_scale=guidance_scale,
                    position_hook_dict={hookpoint: zero_hook},
                )

                for i, ablated_img in enumerate(ablated_images):
                    stem = f"{batch_classes[i]}_{batch_global_indices[i]:04d}"
                    ablated_img.save(os.path.join(ablated_dir, f"{stem}_ablated.png"))

    accelerator.wait_for_everyone()


if __name__ == "__main__":
    fire.Fire(main)


"""
示例：

CUDA_VISIBLE_DEVICES=0,1,2,3 accelerate launch \
  --num_processes 4 \
  scripts/feature_zero_multiple.py \
  --target_feature_groups '[1540,5204,7641,9867,11621,18311,1277,1786,9256,15458,4230]' \
  --output_dir "sae-results/feature_zero_ablation_groups"
"""