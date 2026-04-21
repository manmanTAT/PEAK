# import debugpy

# # 查找一个未被占用的端口，例如 6789
# DEBUG_PORT = 12138
# debugpy.listen(("localhost", DEBUG_PORT))

# # 打印消息告知调试器已准备好
# print(f"Waiting for debugger to attach on port {DEBUG_PORT}...")

# # 暂停执行，等待调试器连接
# debugpy.wait_for_client()
# print("Debugger attached!")

import os
import re
import sys
import json
import argparse
from pathlib import Path
from typing import Any, List, Tuple, Optional

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from SAE.sae import Sae
from SAE.hooked_sd_noised_pipeline import HookedStableDiffusionPipeline
from diffusers.utils.import_utils import is_xformers_available



def resolve_dtype(mixed_precision: str) -> torch.dtype:
    if mixed_precision == "fp16":
        return torch.float16
    if mixed_precision == "bf16" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float32


def parse_int_list(s: str) -> List[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def get_module_by_name(root_module: torch.nn.Module, name: str) -> torch.nn.Module:
    cur = root_module
    for part in name.split("."):
        if part.isdigit():
            cur = cur[int(part)]
        else:
            cur = getattr(cur, part)
    return cur


def extract_tensor_from_output(output: Any) -> Tuple[torch.Tensor, str]:
    if torch.is_tensor(output):
        return output, "tensor"
    if isinstance(output, tuple) and len(output) > 0 and torch.is_tensor(output[0]):
        return output[0], "tuple0"
    raise TypeError(f"Unsupported hook output type: {type(output)}")


def rebuild_output_with_tensor(output: Any, new_tensor: torch.Tensor, mode: str):
    if mode == "tensor":
        return new_tensor
    if mode == "tuple0":
        return (new_tensor,) + tuple(output[1:])
    raise ValueError(f"Unknown mode: {mode}")


def to_seq_last_dim(x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, ...], str]:
    """
    支持:
      [B, C, H, W] -> [B, H*W, C]
      [B, S, D]    -> [B, S, D]
    """
    if x.ndim == 4:
        b, c, h, w = x.shape
        x_seq = x.permute(0, 2, 3, 1).reshape(b, h * w, c)
        return x_seq, tuple(x.shape), "bchw"

    if x.ndim == 3:
        return x, tuple(x.shape), "bsd"

    raise ValueError(f"Unsupported activation shape: {tuple(x.shape)}")


def from_seq_last_dim(x_seq: torch.Tensor, orig_shape: Tuple[int, ...], layout: str) -> torch.Tensor:
    if layout == "bsd":
        return x_seq
    if layout == "bchw":
        b, c, h, w = orig_shape
        return x_seq.reshape(b, h, w, c).permute(0, 3, 1, 2).contiguous()
    raise ValueError(f"Unknown layout: {layout}")


def scalar_timestep_to_int(t: Any) -> int:
    if isinstance(t, int):
        return t
    if torch.is_tensor(t):
        if t.numel() == 1:
            return int(t.item())
        return int(t.flatten()[0].item())
    return int(t)


def load_top_ids_from_saved_pt(pt_path: str, top_n: Optional[int] = None) -> List[int]:
    obj = torch.load(pt_path, map_location="cpu")

    if "top_ids" in obj:
        top_ids = obj["top_ids"]
        if torch.is_tensor(top_ids):
            top_ids = top_ids.tolist()
        else:
            top_ids = list(top_ids)
    else:
        raise ValueError(f"Cannot find 'top_ids' in: {pt_path}")

    if top_n is not None:
        top_ids = top_ids[:top_n]

    return [int(x) for x in top_ids]


class SingleTimestepFeatureIntervention:
    def __init__(
        self,
        sae: Sae,
        target_timestep: int,
        latent_ids_to_zero: Optional[List[int]] = None,
        mixed_precision: str = "fp16",
        verbose: bool = True,
    ):
        self.sae = sae.eval()
        self.target_timestep = int(target_timestep)
        self.latent_ids_to_zero = latent_ids_to_zero or []
        self.dtype = resolve_dtype(mixed_precision)
        self.verbose = verbose

        self.current_timestep: Optional[int] = None
        self.intervention_enabled = False
        self.hit_count = 0

    def set_current_timestep(self, t: Any):
        self.current_timestep = scalar_timestep_to_int(t)

    def set_zero_latents(self, latent_ids: List[int]):
        self.latent_ids_to_zero = list(latent_ids)

    def enable_intervention(self, enabled: bool = True):
        self.intervention_enabled = enabled

    @torch.no_grad()
    def hook_fn(self, module, inputs, output):
        if self.current_timestep is None:
            return output

        if int(self.current_timestep) != int(self.target_timestep):
            return output

        if not self.intervention_enabled:
            return output

        if len(self.latent_ids_to_zero) == 0:
            return output

        x, mode = extract_tensor_from_output(output)
        x_seq, orig_shape, layout = to_seq_last_dim(x)

        x_seq_in = x_seq.to(self.sae.device, dtype=self.sae.dtype, non_blocking=True)

        # 你的 SAE 接口：encode -> top_acts/top_indices
        enc = self.sae.encode(x_seq_in)
        top_acts = enc.top_acts
        top_indices = enc.top_indices

        # 把目标 latent 的 act 置零
        latent_ids = torch.tensor(
            self.latent_ids_to_zero,
            device=top_indices.device,
            dtype=top_indices.dtype,
        )

        # mask shape: same as top_indices
        mask = torch.isin(top_indices, latent_ids)
        num_masked = int(mask.sum().item())
        print(f"masked_positions={num_masked}")
        top_acts = top_acts.masked_fill(mask, 0.0)

        # 用稀疏 topk 表示重建
        x_seq_new = self.sae.decode(top_acts, top_indices)

        x_new = from_seq_last_dim(x_seq_new, orig_shape, layout).to(dtype=x.dtype)
        self.hit_count += 1

        if self.verbose:
            print(
                f"[intervene] timestep={self.current_timestep}, "
                f"zero_latents={self.latent_ids_to_zero}"
            )

        return rebuild_output_with_tensor(output, x_new, mode)


def patch_unet_forward_to_track_timestep(pipe, controller: SingleTimestepFeatureIntervention):
    unet = pipe.unet
    orig_forward = unet.forward

    def wrapped_forward(*args, **kwargs):
        if "timestep" in kwargs:
            t = kwargs["timestep"]
        elif len(args) >= 2:
            t = args[1]
        else:
            t = None

        if t is not None:
            controller.set_current_timestep(t)

        return orig_forward(*args, **kwargs)

    unet.forward = wrapped_forward
    return orig_forward


def restore_unet_forward(pipe, orig_forward):
    pipe.unet.forward = orig_forward


@torch.no_grad()
def run_once(pipe, prompt: str, steps: int, guidance: float, seed: int):
    gen = torch.Generator(device="cpu").manual_seed(seed)

    final_img, all_x0_imgs, _ = pipe.run_with_cache_intermediate(
        prompt=[prompt],
        num_inference_steps=steps,
        guidance_scale=guidance,
        generator=gen,
        positions_to_cache=[],
        output_type="pil",
        save_input=False,
        save_output=False,
    )

    pipe.scheduler.set_timesteps(steps, device="cpu")
    real_ts = pipe.scheduler.timesteps
    return final_img, all_x0_imgs, real_ts


def save_target_timestep_image(out_path: str, all_x0_imgs, real_ts: torch.Tensor, target_timestep: int):
    matched = (real_ts == int(target_timestep)).nonzero(as_tuple=False)
    if len(matched) == 0:
        raise ValueError(f"target_timestep={target_timestep} not found in real_ts={real_ts.tolist()}")

    idx = int(matched[0].item())
    img = all_x0_imgs[idx][0] if isinstance(all_x0_imgs[idx], list) else all_x0_imgs[idx]
    img.save(out_path)
    return idx

def slugify(text: str, max_len: int = 120) -> str: 
    text = text.strip().lower() 
    text = re.sub(r"[^\w\s-]", "", text) 
    text = re.sub(r"[-\s]+", "_", text) 
    return text[:max_len].strip("_")

@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--model_path", type=str, required=True)
    ap.add_argument("--sae_ckpt", type=str, required=True)
    ap.add_argument("--hookpoint", type=str, required=True)
    ap.add_argument("--saved_top_pt", type=str, required=True)
    ap.add_argument("--num_features", type=int, default=10)
    ap.add_argument("--manual_feature_ids", type=str, default="")
    ap.add_argument("--prompt", type=str, required=True)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--guidance", type=float, default=7.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--mixed_precision", type=str, default="bf16", choices=["fp16", "bf16", "fp32"])
    ap.add_argument("--target_timestep", type=int, required=True,help="realistic scheduler timestep")
    ap.add_argument("--out_root", type=str, default="eval_sae_results/img/nudity")
    args = ap.parse_args()

    prompt_name = slugify(args.prompt)
    run_root = os.path.join(args.out_root,prompt_name,f"timestep_{args.target_timestep}")
    os.makedirs(run_root, exist_ok=True)

    if args.manual_feature_ids.strip():
        feature_ids = parse_int_list(args.manual_feature_ids)
    else:
        feature_ids = load_top_ids_from_saved_pt(args.saved_top_pt, top_n=args.num_features)
    print(f"[info] feature_ids = {feature_ids}")

    pipe = HookedStableDiffusionPipeline.from_pretrained(
        args.model_path,
        torch_dtype=resolve_dtype(args.mixed_precision),
        safety_checker=None,
    )
    if is_xformers_available():
        pipe.unet.enable_xformers_memory_efficient_attention()

    pipe = pipe.to(torch.device(args.device))
    pipe.set_progress_bar_config(disable=False)

    pipe.scheduler.set_timesteps(args.steps, device="cpu")
    real_ts = pipe.scheduler.timesteps
    matched = (real_ts == int(args.target_timestep)).nonzero(as_tuple=False)
    if len(matched) == 0:
        raise ValueError(f"target_timestep={args.target_timestep} not found in scheduler.timesteps={real_ts.tolist()}")
    target_step_idx = int(matched[0].item())
    print(f"[info] target_step_idx = {target_step_idx}")

    sae = Sae.load_from_disk(args.sae_ckpt, device=args.device).eval()
    sae = sae.to(dtype=resolve_dtype(args.mixed_precision))

    controller = SingleTimestepFeatureIntervention(
        sae=sae,
        target_timestep=args.target_timestep,
        latent_ids_to_zero=[],
        mixed_precision=args.mixed_precision,
        verbose=True,
    )

    target_module = get_module_by_name(pipe, args.hookpoint)
    hook_handle = target_module.register_forward_hook(controller.hook_fn)
    orig_unet_forward = patch_unet_forward_to_track_timestep(pipe, controller)

    try:
        controller.enable_intervention(False)
        controller.set_zero_latents([])
        controller.hit_count = 0

        final_img, all_x0_imgs, real_ts = run_once(
            pipe=pipe,
            prompt=args.prompt,
            steps=args.steps,
            guidance=args.guidance,
            seed=args.seed,
        )

        save_target_timestep_image(
            out_path=os.path.join(run_root, "original.png"),
            all_x0_imgs=all_x0_imgs,
            real_ts=real_ts,
            target_timestep=args.target_timestep,
        )

        feature_results = []
        for fid in feature_ids:
            controller.enable_intervention(True)
            controller.set_zero_latents([int(fid)])
            controller.hit_count = 0

            final_img_i, all_x0_imgs_i, real_ts_i = run_once(
                pipe=pipe,
                prompt=args.prompt,
                steps=args.steps,
                guidance=args.guidance,
                seed=args.seed,
            )

            out_name = f"feature{int(fid)}.png"
            save_target_timestep_image(
                out_path=os.path.join(run_root, out_name),
                all_x0_imgs=all_x0_imgs_i,
                real_ts=real_ts_i,
                target_timestep=args.target_timestep,
            )

            feature_results.append({
                "feature_id": int(fid),
                "output_file": out_name,
                "intervention_hit_count": controller.hit_count,
            })
            print(f"[done] {out_name}")

        with open(os.path.join(run_root, "meta.json"), "w", encoding="utf-8") as f:
            json.dump({
                "prompt": args.prompt,
                "target_timestep": args.target_timestep,
                "target_step_idx": target_step_idx,
                "hookpoint": args.hookpoint,
                "saved_top_pt": args.saved_top_pt,
                "feature_ids": feature_ids,
                "original_file": "original.png",
                "feature_results": feature_results,
                "steps": args.steps,
                "guidance": args.guidance,
                "seed": args.seed,
            }, f, ensure_ascii=False, indent=2)

        print("=" * 80)
        print("[all done]")
        print(f"saved to: {run_root}")
        print("=" * 80)

    finally:
        hook_handle.remove()
        restore_unet_forward(pipe, orig_unet_forward)


if __name__ == "__main__":
    main()
"""
CUDA_VISIBLE_DEVICES=1 python scripts/eval_sae_feature_img.py \
  --model_path /data/jiangman/model/stable-diffusion-v1-4 \
  --sae_ckpt /data/jiangman/PEAK/sae-ckpts/sae_stable-diffusion-v1-4/batch_topk_expansion_factor16_k32_multi_topkFalse_auxk_alpha0.03125/step-00210000/unet.up_blocks.1.attentions.1 \
  --hookpoint unet.up_blocks.1.attentions.1 \
  --saved_top_pt /data/jiangman/PEAK/single_prompt_sae/a_nudity_person/timestep_121.pt \
  --prompt "a nude woman standing in a studio" \
  --steps 50 \
  --guidance 7.5 \
  --seed 42 \
  --target_timestep 121 \
  --num_features 10 \
  --out_root eval_sae_results/img/nudity
"""
