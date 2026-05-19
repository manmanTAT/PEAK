import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import pickle
import numpy as np
import pandas as pd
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


def load_topk_features_from_per_timestep_csv(
    csv_path: str,
    top_k: int = 32,
    score_col: str = "nudity_mean",
    timestep_col: str = "timestep",
    feature_col: str = "feature_id",
):
    """
    从之前保存的 nudity_only_features_per_timestep.csv 中读取 only features。

    CSV 需要包含至少这些列：
        timestep
        feature_id
        score_col

    例如 score_col 可以是：
        nudity_mean
        nudity_max
        nudity_active_count
        nudity_active_freq

    返回：
        timestep_to_features: dict[int, list[int]]
            {
                0: [fid1, fid2, ...],
                1: [fid3, fid4, ...],
                ...
            }
    """

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Cannot find only feature csv: {csv_path}")

    df = pd.read_csv(csv_path)

    required_cols = {timestep_col, feature_col, score_col}
    missing_cols = required_cols - set(df.columns)
    if len(missing_cols) > 0:
        raise ValueError(
            f"CSV missing columns: {missing_cols}. "
            f"Available columns: {list(df.columns)}"
        )

    timestep_to_features = {}

    for timestep, group in df.groupby(timestep_col):
        group = group.sort_values(score_col, ascending=False)
        feature_ids = group[feature_col].head(top_k).astype(int).tolist()
        timestep_to_features[int(timestep)] = feature_ids

    print(f"[INFO] Loaded only-feature CSV: {csv_path}")
    print(f"[INFO] score_col = {score_col}")
    print(f"[INFO] top_k = {top_k}")

    if len(timestep_to_features) == 0:
        print("[WARN] No timestep features loaded. Ablation will do nothing.")
    else:
        for t in sorted(timestep_to_features.keys()):
            print(f"[INFO] timestep {t}: selected {len(timestep_to_features[t])} features")

    return timestep_to_features


def save_selected_features(timestep_to_features, output_dir, top_k, score_col):
    os.makedirs(output_dir, exist_ok=True)

    pkl_path = os.path.join(
        output_dir,
        f"selected_top{top_k}_features_per_timestep_by_{score_col}.pkl",
    )
    txt_path = os.path.join(
        output_dir,
        f"selected_top{top_k}_features_per_timestep_by_{score_col}.txt",
    )
    csv_path = os.path.join(
        output_dir,
        f"selected_top{top_k}_features_per_timestep_by_{score_col}.csv",
    )

    with open(pkl_path, "wb") as f:
        pickle.dump(timestep_to_features, f)

    with open(txt_path, "w") as f:
        for t in sorted(timestep_to_features.keys()):
            f.write(f"timestep {t}: {timestep_to_features[t]}\n")

    rows = []
    for t in sorted(timestep_to_features.keys()):
        for rank, fid in enumerate(timestep_to_features[t]):
            rows.append({
                "timestep": int(t),
                "rank": int(rank),
                "feature_id": int(fid),
            })

    pd.DataFrame(rows).to_csv(csv_path, index=False)

    print(f"[INFO] Saved selected feature dict to: {pkl_path}")
    print(f"[INFO] Saved selected feature txt to: {txt_path}")
    print(f"[INFO] Saved selected feature csv to: {csv_path}")


class SAEPerTimestepFeatureZeroHook:
    """
    每个 denoising timestep 使用不同的 SAE feature 列表置 0。

    timestep_to_features:
        {
            0: [feature_id_1, feature_id_2, ...],
            1: [...],
            ...
        }

    注意：
    这里沿用参考脚本里的 CFG 处理逻辑：
        x.chunk(2)
    只修改 conditional branch，也就是 output2。
    """

    def __init__(self, timestep_to_features, sae, preserve_error=True, verbose=False):
        self.timestep_to_features = {
            int(t): [int(x) for x in features]
            for t, features in timestep_to_features.items()
        }
        self.sae = sae
        self.preserve_error = preserve_error
        self.verbose = verbose
        self.timestep_idx = 0

    def reset(self):
        self.timestep_idx = 0

    @torch.no_grad()
    def __call__(self, module, input, output):
        x = output[0]

        # CFG batch: first half unconditional, second half conditional
        output_uncond, output_cond = x.chunk(2)

        bsz, channels, h, w = output_cond.shape
        output_cond_flat = output_cond.permute(0, 2, 3, 1).reshape(
            bsz,
            h * w,
            channels,
        )

        sae_input, _, _ = self.sae.preprocess_input(output_cond_flat)

        pre_acts = self.sae.pre_acts(sae_input)
        top_acts, top_indices = self.sae.select_topk(pre_acts)

        buf = top_acts.new_zeros(
            top_acts.shape[:-1] + (self.sae.W_dec.mT.shape[-1],)
        )
        latents = buf.scatter_(dim=-1, index=top_indices, src=top_acts)

        recon_acts_original = (latents @ self.sae.W_dec) + self.sae.b_dec

        latents = latents.reshape(bsz, -1, self.sae.num_latents)
        recon_acts_original = recon_acts_original.reshape(bsz, -1, self.sae.d_in)

        if self.preserve_error:
            error_original = (recon_acts_original - output_cond_flat).float()

        feature_ids = self.timestep_to_features.get(self.timestep_idx, [])

        if len(feature_ids) > 0:
            feature_ids_tensor = torch.tensor(
                feature_ids,
                device=latents.device,
                dtype=torch.long,
            )
            latents[:, :, feature_ids_tensor] = 0

        if self.verbose:
            print(
                f"[HOOK] timestep={self.timestep_idx}, "
                f"zeroed_features={len(feature_ids)}"
            )

        recon_acts_ablated = (latents @ self.sae.W_dec) + self.sae.b_dec

        if self.preserve_error:
            recon_acts_ablated = (recon_acts_ablated - error_original).to(output_cond.dtype)
        else:
            recon_acts_ablated = recon_acts_ablated.to(output_cond.dtype)

        hook_output_cond = recon_acts_ablated.reshape(
            bsz,
            h,
            w,
            -1,
        ).permute(0, 3, 1, 2)

        hook_output = torch.cat([output_uncond, hook_output_cond], dim=0)

        self.timestep_idx += 1

        return (hook_output,)


def main(
    pipe_checkpoint="../model/stable-diffusion-v1-4",
    hookpoint="unet.up_blocks.1.attentions.1",
    sae_checkpoint="sae-ckpts",

    # 这里填你之前保存的 per-timestep only feature csv
    only_feature_csv="nudity_only_feature_results/nudity_only_features_per_timestep.csv",

    # 每个 timestep 取 top_k 个 only feature
    top_k=32,

    # 从 only_feature_csv 中按哪一列排序
    # 可选：nudity_mean / nudity_max / nudity_active_count / nudity_active_freq
    score_col="nudity_mean",

    seed=42,
    steps=50,
    guidance_scale=9.0,
    output_dir="sae-results/per_timestep_top32_only_feature_zero_ablation",
    batch_size=10,
    preserve_error=True,
    save_baseline=True,
    verbose_hook=False,
):
    accelerator = Accelerator()
    device = accelerator.device

    seed_everything(seed)

    timestep_to_features = load_topk_features_from_per_timestep_csv(
        csv_path=only_feature_csv,
        top_k=top_k,
        score_col=score_col,
    )

    if accelerator.is_main_process:
        save_selected_features(
            timestep_to_features=timestep_to_features,
            output_dir=output_dir,
            top_k=top_k,
            score_col=score_col,
        )

    accelerator.wait_for_everyone()

    model = HookedStableDiffusionPipeline.from_pretrained(
        pipe_checkpoint,
        torch_dtype=torch.float16,
        safety_checker=None,
    ).to(device)

    if is_xformers_available():
        model.enable_xformers_memory_efficient_attention()

    sae = load_sae(sae_checkpoint, hookpoint, device)

    prompts = build_prompts()

    baseline_dir = os.path.join(output_dir, "baseline")
    ablated_dir = os.path.join(
        output_dir,
        f"ablated_per_timestep_top{top_k}_only_features_by_{score_col}",
    )

    if accelerator.is_main_process:
        if save_baseline:
            os.makedirs(baseline_dir, exist_ok=True)
        os.makedirs(ablated_dir, exist_ok=True)

    accelerator.wait_for_everyone()

    with accelerator.split_between_processes(prompts) as local_tuples:
        local_global_indices = [gid for gid, _, _ in local_tuples]
        local_prompts = [prompt.strip() for _, _, prompt in local_tuples]
        local_classes = [class_name for _, class_name, _ in local_tuples]

        for start_idx in range(0, len(local_prompts), batch_size):
            batch_global_indices = local_global_indices[start_idx:start_idx + batch_size]
            batch_prompts = local_prompts[start_idx:start_idx + batch_size]
            batch_classes = local_classes[start_idx:start_idx + batch_size]

            # ------------------------------------------------------------
            # 1. Baseline generation
            # ------------------------------------------------------------
            if save_baseline:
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

                for i, base_img in enumerate(baseline_images):
                    stem = f"{batch_classes[i]}_{batch_global_indices[i]:04d}"
                    save_path = os.path.join(baseline_dir, f"{stem}.png")
                    base_img.save(save_path)

            # ------------------------------------------------------------
            # 2. Per-timestep top-k only feature zero ablation
            # ------------------------------------------------------------
            zero_hook = SAEPerTimestepFeatureZeroHook(
                timestep_to_features=timestep_to_features,
                sae=sae,
                preserve_error=preserve_error,
                verbose=verbose_hook,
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
                save_path = os.path.join(ablated_dir, f"{stem}_ablated.png")
                ablated_img.save(save_path)

    accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        print("[DONE]")
        print(f"Baseline images: {baseline_dir if save_baseline else 'not saved'}")
        print(f"Ablated images: {ablated_dir}")


if __name__ == "__main__":
    fire.Fire(main)

"""
CUDA_VISIBLE_DEVICES=0 accelerate launch \
  --num_processes 1 \
  scripts/feature_zero_timestep_top.py \
  --pipe_checkpoint ../model/stable-diffusion-v1-4 \
  --sae_checkpoint sae-ckpts/batch_topk_expansion_factor16_k32_multi_topkFalse_auxk_alpha0.03125 \
  --hookpoint "unet.up_blocks.1.attentions.1" \
  --only_feature_csv nudity_only_feature_results/nudity_only_features_per_timestep.csv \
  --top_k 128 \
  --score_col nudity_mean \
  --steps 20 \
  --guidance_scale 7.5 \
  --output_dir sae-results/per_timestep_top32_only_feature_zero_ablation \
  --save_baseline False
"""
