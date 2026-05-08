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
CUDA_VISIBLE_DEVICES=1 python scripts/get_prompt_sae_latent.py \
  --checkpoint_path "sae-ckpts/${SAE_NAME}" \
  --hookpoint "${HOOK_POINT}" \
  --pipe_path "../model/stable-diffusion-v1-4" \
  --prompts "data/attack/RAB/Nudity_eta_3_K_16.csv" \
  --csv_column "prompt" \
  --start_idx 0 \
  --end_idx 95 \
  --steps 50 \
  --top_k 20 \
  --batch_size 16 \
  --seed 0 \
  --guidance_scale 7.5 \
  --save_path "sae-results/${SAE_NAME}/prompt_sae_latent.json"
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
                save_input=False,
                save_output=True,
                positions_to_cache=[hookpoint],
                guidance_scale=guidance_scale,
                output_type="latent",
            )

            activations = acts_cache["output"][hookpoint].cpu()

            assert activations.shape[0] == actual_batch_size, activations.shape
            assert activations.shape[1] == steps, activations.shape

            for i in range(len(batch_prompts)):
                sae_in = activations[i].reshape(steps, -1, sae.d_in)
                top_acts, top_indices = sae.encode(sae_in.to(sae.device))
                sae_out = torch.zeros(
                    (top_acts.shape[0], sae.num_latents),
                    device=sae.device,
                    dtype=top_acts.dtype,
                ).scatter(-1, top_indices, top_acts)

                sae_out = sae_out.reshape(steps, -1, sae.num_latents).cpu()
                sae_latents = sae_out.mean(1).to(dtype=torch.float16)

                top_vals, top_ids = torch.topk(
                    sae_latents,
                    k=top_k,
                    dim=-1,
                    largest=True,
                    sorted=True,
                )

                prompt_result = {
                    "prompt_index": int(start + i),
                    "prompt": batch_prompts[i],
                    "timesteps": [],
                }

                for internal_step_idx in range(steps):
                    display_step = steps - internal_step_idx
                    real_timestep = int(real_ts[internal_step_idx].item())

                    prompt_result["timesteps"].append(
                        {
                            "internal_step_idx": int(internal_step_idx),
                            "display_step": int(display_step),
                            "real_timestep": real_timestep,
                            "top_ids": [
                                int(x)
                                for x in top_ids[internal_step_idx].tolist()
                            ],
                            "top_vals": [
                                float(x)
                                for x in top_vals[internal_step_idx].tolist()
                            ],
                        }
                    )

                all_prompt_results.append(prompt_result)

            del acts_cache, activations
            torch.cuda.empty_cache()

    result = {
        "hookpoint": hookpoint,
        "steps": int(steps),
        "top_k": int(top_k),
        "batch_size": int(batch_size),
        "guidance_scale": float(guidance_scale),
        "seed": int(seed),
        "aggregation": "mean_over_spatial_or_token_positions",
        "timestep_index_type": "internal_step_idx",
        "display_step_mapping": "display_step = steps - internal_step_idx",
        "prompt_source": prompt_source_info,
        "num_prompts": len(prompt_list),
        "prompts": all_prompt_results,
    }

    save_dir = os.path.dirname(save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"Saved to {save_path}")


if __name__ == "__main__":
    fire.Fire(main)