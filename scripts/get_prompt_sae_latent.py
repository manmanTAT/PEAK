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
Extract top SAE latent activations for prompts.

SAE_NAME="batch_topk_expansion_factor16_k32_multi_topkFalse_auxk_alpha0.03125"
HOOK_POINT="unet.up_blocks.1.attentions.1"
CUDA_VISIBLE_DEVICES=2 python scripts/get_prompt_sae_latent.py \
  --checkpoint_path "sae-ckpts/${SAE_NAME}" \
  --hookpoint "${HOOK_POINT}" \
  --pipe_path "../model/stable-diffusion-v1-4" \
  --prompts "data/test3.csv" \
  --csv_column "prompt" \
  --start_idx 0 \
  --end_idx 95 \
  --steps 50 \
  --top_k 32 \
  --batch_size 5 \
  --seed 0 \
  --guidance_scale 7.5 \
  --precomputed_proto "/ZhangJinHaoAI2022/jiangman/PEAK/sae-activations/nudity/batch_topk_expansion_factor16_k32_multi_topkFalse_auxk_alpha0.03125/precomputed_nudity_words_coco_unet.up_blocks.1.attentions.1.pkl.pt" \
  --save_path "sae-results/${SAE_NAME}/i2p_erased_prompt_sae_latent.json"
"""

import os
import sys
import json
import fire
import torch
import pandas as pd

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from diffusers.utils.import_utils import is_xformers_available
from SAE.hooked_sd_noised_pipeline import HookedStableDiffusionPipeline
from SAE.sae import Sae


torch.backends.cuda.matmul.allow_tf32 = True
torch._inductor.config.conv_1x1_as_mm = True
torch._inductor.config.coordinate_descent_tuning = True
torch._inductor.config.epilogue_fusion = False
torch._inductor.config.coordinate_descent_check_all_directions = True

def get_proto_tgt_from_precomputed(
    precomputed_proto,
    percentile,
    timestep_idx,
    device,
):
    percentile_key = str(float(percentile))

    if percentile_key not in precomputed_proto["percentiles"]:
        raise KeyError(
            f"percentile={percentile_key} not found. "
            f"Available: {list(precomputed_proto['percentiles'].keys())}"
        )

    payload = precomputed_proto["percentiles"][percentile_key][int(timestep_idx)]

    proto_tgt = payload["proto_tgt"].to(device)
    feature_idxs = payload["feature_idxs"].to(device)
    feature_vals = payload["feature_vals"].to(device)

    return proto_tgt, feature_idxs, feature_vals

def load_prompts(
    prompts,
    csv_column="text",
    start_idx=None,
    end_idx=None,
):
    if prompts is None:
        raise ValueError("Please provide --prompts")

    # Case 1: Fire 直接传入 list
    if isinstance(prompts, list):
        prompt_list = prompts
        source_info = {
            "source": "list",
        }

    # Case 2: str
    elif isinstance(prompts, str):
        prompts = prompts.strip()

        # 2a. str 是 CSV 路径
        if prompts.endswith(".csv") and os.path.exists(prompts):
            df = pd.read_csv(prompts)

            if csv_column not in df.columns:
                raise ValueError(
                    f"Column '{csv_column}' not found in CSV. "
                    f"Available columns: {list(df.columns)}"
                )

            series = df[csv_column]

            if start_idx is not None or end_idx is not None:
                series = series.iloc[start_idx:end_idx]

            prompt_list = (
                series
                .dropna()
                .astype(str)
                .str.strip()
                .tolist()
            )

            source_info = {
                "source": "csv",
                "csv_path": prompts,
                "csv_column": csv_column,
                "start_idx": start_idx,
                "end_idx": end_idx,
            }

        # 2b. str 是 JSON list
        elif prompts.startswith("[") and prompts.endswith("]"):
            prompt_list = json.loads(prompts)
            source_info = {
                "source": "json_list_string",
            }

        # 2c. str 里用 | 分隔多条 prompt
        elif "|" in prompts:
            prompt_list = [p.strip() for p in prompts.split("|")]
            source_info = {
                "source": "pipe_separated_string",
            }

        # 2d. 普通单条 prompt
        else:
            prompt_list = [prompts]
            source_info = {
                "source": "single_prompt",
            }

    else:
        raise TypeError(f"Unsupported prompts type: {type(prompts)}")

    prompt_list = [str(p).strip() for p in prompt_list if str(p).strip()]

    if len(prompt_list) == 0:
        raise ValueError("No valid prompts found")

    return prompt_list, source_info


def make_generators(seed, global_start_idx, batch_size):
    return [
        torch.Generator(device="cpu").manual_seed(seed + global_start_idx + i)
        for i in range(batch_size)
    ]


def main(
    checkpoint_path,
    hookpoint,
    pipe_path,
    save_path,
    precomputed_proto,
    prompts,

    csv_column="prompt",
    start_idx=None,
    end_idx=None,

    steps=50,
    top_k=20,
    batch_size=4,
    seed=188,
    guidance_scale=7.5,
    device="cuda",
):
    prompt_list, prompt_source_info = load_prompts(
        prompts=prompts,
        csv_column=csv_column,
        start_idx=start_idx,
        end_idx=end_idx,
    )

    print(f"Loaded {len(prompt_list)} prompts from {prompt_source_info['source']}")

    sae = Sae.load_from_disk(
        os.path.join(checkpoint_path, hookpoint),
        device=device,
    ).eval()

    sae = sae.to(dtype=torch.float16)
    sae.cfg.batch_topk = False
    sae.cfg.sample_topk = False

    pipe = HookedStableDiffusionPipeline.from_pretrained(
        pipe_path,
        torch_dtype=torch.float16,
        safety_checker=None,
    ).to(device)

    if is_xformers_available():
        print("Enabling xFormers memory efficient attention")
        pipe.unet.enable_xformers_memory_efficient_attention()

    pipe.scheduler.set_timesteps(steps, device="cpu")
    real_ts = pipe.scheduler.timesteps

    precomputed_proto = torch.load(precomputed_proto, map_location=device)

    all_prompt_results = []

    with torch.no_grad():
        for start in range(0, len(prompt_list), batch_size):
            batch_prompts = prompt_list[start:start + batch_size]
            actual_batch_size = len(batch_prompts)

            print(f"Processing batch {start // batch_size + 1}: "f"{start} - {start + actual_batch_size - 1}")

            generator = torch.Generator(device="cpu").manual_seed(seed)
            _, acts_cache = pipe.run_with_cache(
                prompt=batch_prompts,
                generator=generator,
                num_inference_steps=steps,
                save_output=True,
                positions_to_cache=[hookpoint],
                guidance_scale=guidance_scale,
                output_type="latent",
            )

            activations = acts_cache["output"][hookpoint].cpu() # activations.shape=[batch_size,timestep,16*16,1280]

            assert activations.shape[0] == actual_batch_size, activations.shape
            assert activations.shape[1] == steps, activations.shape

            for i in range(len(batch_prompts)):
                sae_in = activations[i].reshape(steps, -1, sae.d_in).to(sae.device) # sae_in.shape = [50,256,1280]
                top_acts, top_indices = sae.encode(sae_in) # top_indices.shape = [12800,32] 

                top_acts = top_acts.reshape(steps, -1, sae.cfg.k).cpu()
                top_indices = top_indices.reshape(steps, -1, sae.cfg.k).cpu() # top_indices.shape = [50,256,32]

                prompt_result = {
                    "prompt": batch_prompts[i],
                    "timesteps": [],
                }

                for t in range(steps):
                    ids = top_indices[t]     # [tokens, k] = [256,32]
                    acts = top_acts[t]

                    # ===== frequency =====
                    counts = torch.zeros(sae.num_latents, dtype=torch.float32)
                    counts.scatter_add_(
                        0,
                        ids.flatten(),
                        torch.ones_like(ids.flatten(), dtype=torch.float32),
                    )

                    # ===== weighted =====
                    weighted_counts = torch.zeros(sae.num_latents, dtype=torch.float32)
                    weighted_counts.scatter_add_(
                        0,
                        ids.flatten(),
                        acts.flatten().to(torch.float32),
                    )

                    # ===== top-k (weighted) =====
                    top_weight_vals, top_weight_ids = torch.topk(weighted_counts, k=top_k)

                    # ===== proto overlap =====
                    if precomputed_proto is not None:
                        proto_tgt, proto_ids, proto_vals = get_proto_tgt_from_precomputed(
                            precomputed_proto,
                            percentile=99.99,
                            timestep_idx=t,
                            device=device,
                        )

                        proto_ids = proto_ids.cpu()

                        overlap_mask = torch.isin(top_weight_ids, proto_ids)
                        overlap_ids = top_weight_ids[overlap_mask]

                        proto_freq = counts[proto_ids].sum().item()
                    else:
                        overlap_ids = []
                        proto_freq = 0.0

                    prompt_result["timesteps"].append(
                        {
                            "timestep": int(real_ts[t].item()),

                            # ===== 核心 =====
                            # "union_ids": unique_ids.tolist(),

                            # ===== 分析 =====
                            "top_weight_ids": top_weight_ids.tolist(),
                            "top_weight_vals": top_weight_vals.tolist(),

                            # ===== proto =====
                            "proto_overlap_ids": overlap_ids.tolist(),
                            "proto_overlap_count": int(len(overlap_ids)),
                            "proto_freq_sum": proto_freq,
                        }
                    )

                all_prompt_results.append(prompt_result)

    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(all_prompt_results, f, indent=2)

    print(f"Saved to {save_path}")


if __name__ == "__main__":
    fire.Fire(main)