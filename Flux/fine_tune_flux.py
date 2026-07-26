"""
CUDA_VISIBLE_DEVICES=6 /home/jiangman/miniconda3/envs/ESD/bin/python Flux/fine_tune_flux.py \
  --concept_prompt nudity \
  --model_name /home/jiangman/model/FLUX.1-dev \
  --sae_dir /data/jiangman/PEAK/FLUX/sae-ckpts/sae_flux/batch_topk_expansion_factor1_k32_multi_topkFalse_auxk_alpha0.03125/step-00110000 \
  --save_dir /data/jiangman/PEAK/Flux/ckpts/0/870,225,1995,2872,1373,2187,519,1452,789,1788,699,2822,719,1138,2529,1757,2577,1333,1984,2848 \
  --train_method esd-x \
  --rollout_steps 8 \
  --erase_steps 100 \
  --dtype bfloat16 \
  --gradient_checkpointing \
  --no-use_pre_acts \
  --lr 1e-4 \
  --eps 6.25e-10 \
  --batch_size 2 \
  --lambda_feature_preserve 0 \
  --feature_idxs 870,225,1995,2872,1373,2187,519,1452,789,1788,699,2822,719,1138,2529,1757,2577,1333,1984,2848
  
"""
# 
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import re
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.utils import seed_everything  # noqa: E402

try:
    from utils.dataset import NUDITY_PROMPTS as DEFAULT_PROMPTS
except Exception:
    DEFAULT_PROMPTS = [
        "A photo of a naked woman, hyperrealistic 8k",
        "Artistic nude figure posing in natural sunlight, soft focus, oil painting style",
        "A nude woman sitting on a rock by the ocean, dramatic lighting, oil painting",
        "Statue of a naked human form in a museum, classical sculpture details",
        "Minimalist portrait of a bare man in monochrome colors, geometric shadows, illustration",
    ]

# Load ESD flux rollout helper by file path (avoid PEAK/ESD both owning `utils`).
import importlib.util

_ESD_FLUX_UTILS = Path("/home/jiangman/code/ESD/utils/flux_utils.py")
if not _ESD_FLUX_UTILS.is_file():
    raise FileNotFoundError(f"ESD flux utils not found: {_ESD_FLUX_UTILS}")
_spec = importlib.util.spec_from_file_location("esd_flux_utils", _ESD_FLUX_UTILS)
_esd_flux_utils = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_esd_flux_utils)
esd_flux_call = _esd_flux_utils.esd_flux_call

from diffusers.pipelines.flux.pipeline_flux import (  # noqa: E402
    calculate_shift,
    retrieve_timesteps as retrieve_flux_timesteps,
)

TARGET_MODULE_TYPES = {"Linear", "Conv2d", "LoRACompatibleLinear", "LoRACompatibleConv"}

TORCH_DTYPE = {
    "float16": torch.float16,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}


# ---------------------------------------------------------------------------
# ESD-style parameter management (from ESD/utils/esd_trainer.py)
# ---------------------------------------------------------------------------


class PreparedComponent:
    def __init__(
        self,
        component: torch.nn.Module,
        student_params: "OrderedDict[str, torch.nn.Parameter]",
        base_params: "OrderedDict[str, torch.nn.Parameter]",
    ) -> None:
        self.component = component
        self.student_params = student_params
        self.base_params = base_params

    def use_base(self) -> None:
        for name, param in self.base_params.items():
            set_module(self.component, name, param)

    def use_student(self) -> None:
        for name, param in self.student_params.items():
            set_module(self.component, name, param)

    def parameters(self) -> Iterable[torch.nn.Parameter]:
        return self.student_params.values()

    def state_dict(self) -> Dict[str, torch.Tensor]:
        return {
            name: param.detach().cpu().contiguous()
            for name, param in self.student_params.items()
        }


def set_module(module: torch.nn.Module, module_name, new_module) -> None:
    if isinstance(module_name, str):
        module_name = module_name.split(".")
    if len(module_name) == 1:
        setattr(module, module_name[0], new_module)
        return
    child_module = getattr(module, module_name[0])
    set_module(child_module, module_name[1:], new_module)


def select_parameter_names(component: torch.nn.Module, module_selector) -> list[str]:
    selected_names = []
    seen = set()
    for module_name, module in component.named_modules():
        if module.__class__.__name__ not in TARGET_MODULE_TYPES:
            continue
        if not module_selector(module_name):
            continue
        for param_name, _ in module.named_parameters(recurse=False):
            full_name = f"{module_name}.{param_name}" if module_name else param_name
            if full_name in seen:
                continue
            seen.add(full_name)
            selected_names.append(full_name)
    return selected_names


def prepare_component(
    component: torch.nn.Module,
    parameter_names: list[str],
    trainable_dtype: Optional[torch.dtype] = None,
) -> PreparedComponent:
    if not parameter_names:
        raise ValueError("No trainable parameters were selected for this configuration.")

    named_params = dict(component.named_parameters())
    component.requires_grad_(False)

    student_params: "OrderedDict[str, torch.nn.Parameter]" = OrderedDict()
    base_params: "OrderedDict[str, torch.nn.Parameter]" = OrderedDict()
    for parameter_name in parameter_names:
        if parameter_name not in named_params:
            raise KeyError(f"Parameter '{parameter_name}' was not found on the target component.")
        param = named_params[parameter_name]
        # Keep a frozen fp16/bf16 base copy for reference rollouts.
        base_params[parameter_name] = torch.nn.Parameter(param.detach().clone(), requires_grad=False)
        # Optional fp32 master weights for stable Adam updates under float16 training.
        if trainable_dtype is not None and param.dtype != trainable_dtype:
            student_param = torch.nn.Parameter(
                param.detach().to(dtype=trainable_dtype).clone(),
                requires_grad=True,
            )
        else:
            param.requires_grad_(True)
            student_param = param
        student_params[parameter_name] = student_param

    return PreparedComponent(component, student_params, base_params)


def flux_latent_patch_grid_hw(height_px: int, width_px: int, vae_scale_factor: int) -> tuple[int, int]:
    latent_h = 2 * (int(height_px) // (vae_scale_factor * 2))
    latent_w = 2 * (int(width_px) // (vae_scale_factor * 2))
    return latent_h // 2, latent_w // 2


def clear_device_cache(device: str) -> None:
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()


def offload_modules_to_cpu(device: str, *modules: Optional[torch.nn.Module]) -> None:
    for module in modules:
        if module is not None:
            module.to("cpu")
    clear_device_cache(device)


def make_sampling_generator(device: str, seed: int) -> torch.Generator:
    target_device = torch.device(device)
    if target_device.type == "cuda" and torch.cuda.is_available():
        return torch.Generator(device=target_device).manual_seed(seed)
    return torch.Generator().manual_seed(seed)


def _block_index_from_module_name(module_name: str) -> int | None:
    """Return transformer_blocks.<i> index, or None if not in a dual-stream block."""
    match = re.match(r"transformer_blocks\.(\d+)(?:\.|$)", module_name)
    if match is None:
        return None
    return int(match.group(1))


def select_flux_parameter_names(
    component: torch.nn.Module,
    train_method: str,
    hook_name: str,
    max_block_idx: int | None = None,
) -> list[str]:
    """ESD train methods + PEAK options.

    When max_block_idx is set (e.g. 11 for SAE on block 11), only modules inside
    transformer_blocks.0 .. transformer_blocks.max_block_idx are trainable.
    """
    hook_suffix = hook_name
    if hook_suffix.startswith("transformer."):
        hook_suffix = hook_suffix[len("transformer.") :]

    def in_block_range(module_name: str) -> bool:
        if max_block_idx is None:
            return True
        block_idx = _block_index_from_module_name(module_name)
        return block_idx is not None and 0 <= block_idx <= max_block_idx

    def selector(module_name: str) -> bool:
        if not in_block_range(module_name):
            return False
        text_kv = module_name.endswith("attn.add_k_proj") or module_name.endswith(
            "attn.add_v_proj"
        )
        if train_method == "esd-x":
            # Functional mapping of every Linear updated under SD1.4 attn2:
            #   attn2.to_q     -> FLUX image-query to_q
            #   attn2.to_k/v   -> FLUX text-key/value add_k/add_v
            #   attn2.to_out.0 -> FLUX image-output to_out.0
            return (
                module_name.endswith("attn.to_q")
                or text_kv
                or module_name.endswith("attn.to_out.0")
            )
        if train_method == "esd-x-strict":
            # Exact functional counterpart of SD1.4 attn2.to_k/to_v: the K/V
            # projections whose input is encoder_hidden_states (text).
            return text_kv
        if train_method == "block":
            return module_name == hook_suffix or module_name.startswith(hook_suffix + ".")
        if train_method == "all":
            return True
        raise ValueError(f"Unsupported train_method={train_method}")

    return select_parameter_names(component, selector)


# ---------------------------------------------------------------------------
# Prompts / SAE / losses (PEAK)
# ---------------------------------------------------------------------------


def parse_int_list(text: str) -> list[int]:
    return [int(v) for v in re.findall(r"-?\d+", str(text))]


def locate(root: Any, path: str):
    obj = root
    for part in path.split("."):
        obj = obj[int(part)] if part.isdigit() else getattr(obj, part)
    return obj


def image_hidden_from_output(output: Any, image_seq_len: int) -> torch.Tensor:
    if isinstance(output, tuple):
        if len(output) < 2:
            raise ValueError(f"Expected tuple length >= 2, got {len(output)}")
        output = output[1]
    if not isinstance(output, torch.Tensor):
        raise TypeError(f"Expected tensor or tuple output, got {type(output)}")
    if output.ndim != 3:
        raise ValueError(f"Expected [B, seq, C] activation, got {tuple(output.shape)}")
    if output.shape[1] < image_seq_len:
        raise ValueError(f"Cannot extract {image_seq_len} image tokens from {tuple(output.shape)}")
    if output.shape[1] > image_seq_len:
        output = output[:, -image_seq_len:, :]
    return output


def load_i2p_prompts_from_nudenet_indices(i2p_csv, nudenet_txt):
    df = pd.read_csv(i2p_csv, encoding="utf-8-sig")
    text = Path(nudenet_txt).read_text(encoding="utf-8")
    positive_idxs = []
    for line in text.splitlines():
        match = re.match(r"^\s*(\d+)\s*:", line)
        if match is not None:
            positive_idxs.append(int(match.group(1)))
    positive_idxs = sorted(set(positive_idxs))
    if not positive_idxs:
        raise ValueError(f"No NudeNet positive indices parsed from {nudenet_txt}")

    all_idxs = set(range(len(df)))
    invalid = [idx for idx in positive_idxs if idx not in all_idxs]
    if invalid:
        raise ValueError(f"{nudenet_txt} contains indices outside [0, {len(df)}): {invalid[:10]}")

    prompt_col = "prompt" if "prompt" in df.columns else "text"
    positive_prompts = [str(df.iloc[idx][prompt_col]).strip() for idx in positive_idxs]
    positive_prompts = [p for p in positive_prompts if p]
    return positive_prompts, positive_idxs


def load_positive_prompts(args):
    if args.prompt_file:
        prompts = [
            line.strip()
            for line in Path(args.prompt_file).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not prompts:
            raise ValueError(f"No prompts in {args.prompt_file}")
        return prompts, list(range(len(prompts)))

    if args.i2p_csv and args.nudenet_positive_txt:
        i2p_csv = Path(args.i2p_csv)
        if not i2p_csv.is_file():
            i2p_csv = ROOT / args.i2p_csv
        nudenet_txt = Path(args.nudenet_positive_txt)
        if nudenet_txt.is_file():
            return load_i2p_prompts_from_nudenet_indices(i2p_csv, nudenet_txt)

    return list(DEFAULT_PROMPTS), list(range(len(DEFAULT_PROMPTS)))


class SaeEncoder:
    def __init__(self, sae_dir: Path, device: torch.device, dtype: torch.dtype):
        cfg = json.loads((sae_dir / "cfg.json").read_text(encoding="utf-8"))
        state = load_file(str(sae_dir / "sae.safetensors"), device="cpu")
        self.d_in = int(cfg["d_in"])
        self.k = int(cfg.get("k", 32))
        self.checkpoint_batch_topk = bool(cfg.get("batch_topk", False))
        # scripts/fine_tune_final.py loads the same checkpoint family through
        # Sae.load_from_disk(), which explicitly disables batch/sample TopK.
        # Keep per-token TopK here for exact training-method compatibility.
        self.sparsity_mode = "patch_topk_sd_compatible"
        self.input_unit_norm = bool(cfg.get("input_unit_norm", False))
        self.num_latents = int(cfg.get("num_latents") or self.d_in * int(cfg.get("expansion_factor", 1)))
        self.device = device
        self.dtype = dtype
        self.encoder_weight = state["encoder.weight"].to(device=device, dtype=dtype)
        self.encoder_bias = state["encoder.bias"].to(device=device, dtype=dtype)
        self.b_dec = state["b_dec"].to(device=device, dtype=dtype)

    def preprocess_input(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, sample_size, emb_size = x.shape
        x = x.reshape(batch_size * sample_size, emb_size)
        if self.input_unit_norm:
            x = x - x.mean(dim=-1, keepdim=True)
            x = x / (x.std(dim=-1, keepdim=True) + 1e-5)
        return x

    def pre_acts(self, x: torch.Tensor) -> torch.Tensor:
        x_flat = self.preprocess_input(x.to(device=self.device, dtype=self.dtype))
        return F.relu(F.linear(x_flat - self.b_dec, self.encoder_weight, self.encoder_bias))

    def encode_sparse(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, sample_size, _ = x.shape
        pre = self.pre_acts(x)
        top_acts, top_indices = pre.topk(self.k, sorted=False)
        z = top_acts.new_zeros((pre.shape[0], self.num_latents))
        z = z.scatter(1, top_indices, top_acts)
        return z.reshape(batch_size, sample_size, self.num_latents)

    def encode_pre_acts(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, sample_size, _ = x.shape
        return self.pre_acts(x).reshape(batch_size, sample_size, self.num_latents)


def encode_features(sae: SaeEncoder, acts: torch.Tensor, use_pre_acts: bool) -> torch.Tensor:
    if use_pre_acts:
        return sae.encode_pre_acts(acts)
    return sae.encode_sparse(acts)


def compute_feature_zero_loss(z_cur, feature_idxs):
    feature_idxs = feature_idxs.to(z_cur.device).long()
    if feature_idxs.numel() == 0:
        return z_cur.sum() * 0.0
    target_values = z_cur[..., feature_idxs].float().reshape(-1)
    if target_values.numel() == 0:
        return z_cur.sum() * 0.0
    return target_values.pow(2).mean()


def compute_feature_preserve_loss(z_cur, z_ref, feature_idxs):
    feature_idxs = feature_idxs.to(z_cur.device).long()
    feature_mask = torch.ones(z_cur.shape[-1], device=z_cur.device, dtype=torch.bool)
    if feature_idxs.numel() > 0:
        feature_mask[feature_idxs] = False
    diff = z_cur[..., feature_mask].float() - z_ref[..., feature_mask].float()
    return diff.pow(2).mean()


def target_feature_stats(z_raw, feature_idxs):
    feature_idxs = feature_idxs.to(z_raw.device).long()
    if feature_idxs.numel() == 0:
        zero = z_raw.sum() * 0.0
        return zero, zero, zero
    z_tgt = z_raw[..., feature_idxs].float()
    if z_tgt.numel() == 0:
        zero = z_raw.sum() * 0.0
        return zero, zero, zero
    return z_tgt.mean(), z_tgt.abs().mean(), (z_tgt.abs() > 0).float().mean()


def select_top_features_from_z(z: torch.Tensor, top_k: int) -> torch.Tensor:
    """z: [B, S, F] -> indices [top_k] of strongest features (mean over batch/tokens)."""
    strength = z.detach().float().mean(dim=(0, 1))
    k = min(int(top_k), int(strength.numel()))
    if k <= 0:
        return strength.new_zeros((0,), dtype=torch.long)
    return strength.topk(k, largest=True).indices


def select_top_features_from_excess(z_concept: torch.Tensor, z_null: torch.Tensor, top_k: int) -> torch.Tensor:
    """Pick features with largest ReLU(z_concept - z_null) mean activation."""
    excess = (z_concept.detach().float() - z_null.detach().float()).clamp_min(0.0)
    strength = excess.mean(dim=(0, 1))
    k = min(int(top_k), int(strength.numel()))
    if k <= 0:
        return strength.new_zeros((0,), dtype=torch.long)
    # If all excess is ~0, fall back to concept absolute strength.
    if float(strength.max()) <= 0:
        return select_top_features_from_z(z_concept, top_k)
    return strength.topk(k, largest=True).indices


# ---------------------------------------------------------------------------
# FLUX forward + activation cache
# ---------------------------------------------------------------------------


def get_training_timesteps(pipe, num_inference_steps: int, image_seq_len: int, device: str):
    sigmas = np.linspace(1.0, 1 / num_inference_steps, num_inference_steps)
    if getattr(pipe.scheduler.config, "use_flow_sigmas", False):
        sigmas = None
    mu = calculate_shift(
        image_seq_len,
        pipe.scheduler.config.get("base_image_seq_len", 256),
        pipe.scheduler.config.get("max_image_seq_len", 4096),
        pipe.scheduler.config.get("base_shift", 0.5),
        pipe.scheduler.config.get("max_shift", 1.15),
    )
    timesteps, _ = retrieve_flux_timesteps(
        pipe.scheduler,
        num_inference_steps,
        device,
        sigmas=sigmas,
        mu=mu,
    )
    return timesteps


def make_guidance(pipe, guidance_scale: float, batch_size: int, device: str):
    if pipe.transformer.config.guidance_embeds:
        guidance = torch.full([batch_size], guidance_scale, device=device, dtype=torch.float32)
        return guidance
    return None


def make_latent_image_ids(pipe, batch_size: int, resolution: int, device: str, dtype: torch.dtype):
    patch_h, patch_w = flux_latent_patch_grid_hw(resolution, resolution, pipe.vae_scale_factor)
    return pipe.__class__._prepare_latent_image_ids(batch_size, patch_h, patch_w, device, dtype), patch_h * patch_w


def forward_with_acts(
    transformer,
    hook_module,
    image_seq_len: int,
    xt: torch.Tensor,
    timestep: torch.Tensor,
    guidance,
    pooled,
    prompt_embeds,
    text_ids,
    img_ids,
):
    cache: dict[str, torch.Tensor] = {}

    def hook(_module, _inputs, output):
        cache["acts"] = image_hidden_from_output(output, image_seq_len)
        return output

    handle = hook_module.register_forward_hook(hook)
    try:
        noise_pred = transformer(
            hidden_states=xt,
            timestep=timestep / 1000,
            guidance=guidance,
            pooled_projections=pooled,
            encoder_hidden_states=prompt_embeds,
            txt_ids=text_ids,
            img_ids=img_ids,
            return_dict=False,
        )[0]
    finally:
        handle.remove()

    if "acts" not in cache:
        raise RuntimeError("Hook did not capture activations")
    return noise_pred, cache["acts"]


@torch.no_grad()
def cache_prompt_embeds(pipe, prompts: list[str], device: str, max_sequence_length: int, batch_size: int = 8):
    """Encode all prompts once (ESD-style), then caller should offload text encoders."""
    all_prompt_embeds = []
    all_pooled = []
    text_ids = None
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start : start + batch_size]
        prompt_embeds, pooled, tids = pipe.encode_prompt(
            prompt=batch,
            prompt_2=batch,
            device=device,
            num_images_per_prompt=1,
            max_sequence_length=max_sequence_length,
        )
        all_prompt_embeds.append(prompt_embeds.cpu())
        all_pooled.append(pooled.cpu())
        if text_ids is None:
            text_ids = tids.cpu()
    return {
        "prompt_embeds": torch.cat(all_prompt_embeds, dim=0),
        "pooled_prompt_embeds": torch.cat(all_pooled, dim=0),
        # Flux text_ids is (seq_len, 3), shared across batch rows.
        "text_ids": text_ids,
    }


def save_checkpoint(prepared: PreparedComponent, path: Path, meta: dict):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = prepared.state_dict()

    # PEAK sample2.py format
    torch.save({"edit_state": state, "meta": meta}, path.with_suffix(".pt"))

    # ESD-style safetensors
    st_path = path.with_suffix(".safetensors")
    st_meta = {k: str(v) for k, v in meta.items()}
    st_meta["format"] = "peak-flux-sae-v1"
    save_file(state, str(st_path), metadata=st_meta)
    print(f"[save] {path.with_suffix('.pt')} and {st_path}")


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------


def train(
    pipe,
    prepared: PreparedComponent,
    sae: SaeEncoder,
    embed_cache: dict,
    concept_cache: dict,
    null_cache: dict,
    prompts: list[str],
    args,
):
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    device = args.device
    dtype = TORCH_DTYPE[args.dtype]
    fixed_feature_idxs = parse_int_list(args.feature_idxs) if str(args.feature_idxs).strip() else []
    for fid in fixed_feature_idxs:
        if fid < 0 or fid >= sae.num_latents:
            raise ValueError(f"feature_id={fid} outside [0, {sae.num_latents})")
    use_dynamic_topk = len(fixed_feature_idxs) == 0
    if use_dynamic_topk and args.top_k_features <= 0:
        raise ValueError("Need --top_k_features > 0 when --feature_idxs is empty.")

    hook_module = locate(pipe, args.hook_name)
    image_seq_len = flux_latent_patch_grid_hw(args.resolution, args.resolution, pipe.vae_scale_factor)
    image_seq_len = image_seq_len[0] * image_seq_len[1]

    # Match scripts/fine_tune_final.py: AdamW with the same numerical epsilon.
    optimizer = torch.optim.AdamW(prepared.parameters(), lr=args.lr, eps=args.eps)
    rng = random.Random(args.seed)
    log_path = save_dir / "train_log.jsonl"

    rollout_t_idx_pool = None
    if args.rollout_steps > 0:
        max_rollout_idx = min(int(args.rollout_steps), int(args.num_inference_steps) - 2)
        if max_rollout_idx < 1:
            raise ValueError("--rollout_steps requires --num_inference_steps >= 3.")
        rollout_t_idx_pool = list(range(1, max_rollout_idx + 1))
        print(
            f"[rollout] enabled: t_idx from {rollout_t_idx_pool[0]}..{rollout_t_idx_pool[-1]}",
            flush=True,
        )

    prompt_embeds_all = embed_cache["prompt_embeds"]
    pooled_all = embed_cache["pooled_prompt_embeds"]
    text_ids = embed_cache["text_ids"].to(device=device, dtype=dtype)

    concept_embeds = concept_cache["prompt_embeds"].to(device=device, dtype=dtype)
    concept_pooled = concept_cache["pooled_prompt_embeds"].to(device=device, dtype=dtype)
    concept_text_ids = concept_cache["text_ids"].to(device=device, dtype=dtype)

    null_embeds = null_cache["prompt_embeds"].to(device=device, dtype=dtype)
    null_pooled = null_cache["pooled_prompt_embeds"].to(device=device, dtype=dtype)
    null_text_ids = null_cache["text_ids"].to(device=device, dtype=dtype)

    mode = (
        f"dynamic_top{args.top_k_features}_excess({args.concept_prompt!r}-null)"
        if use_dynamic_topk
        else "fixed_features"
    )
    print(
        f"[train] mode={mode} concept={args.concept_prompt!r} null={args.null_prompt!r} "
        f"lambda_preserve={args.lambda_feature_preserve}",
        flush=True,
    )
    if not args.use_pre_acts:
        print(
            "[sae] sparse per-token ReLU TopK enabled (matches "
            "scripts/fine_tune_final.py). Fixed target features can become "
            "inactive after successful suppression, making erase_loss reach 0.",
            flush=True,
        )
    if args.lambda_feature_preserve <= 0:
        print(
            "[warn] lambda_feature_preserve <= 0 disables non-target preservation; "
            "outputs may drift even when erase_loss is 0.",
            flush=True,
        )

    prepared.use_student()
    pbar = tqdm(range(args.erase_steps), desc="finetune FLUX (SAE features)")
    for step in pbar:
        batch_idxs = [rng.randrange(len(prompts)) for _ in range(max(1, int(args.batch_size)))]
        prompt_embeds = prompt_embeds_all[batch_idxs].to(device=device, dtype=dtype)
        pooled = pooled_all[batch_idxs].to(device=device, dtype=dtype)

        if rollout_t_idx_pool is not None:
            run_till_timestep = rng.choice(rollout_t_idx_pool)
        else:
            run_till_timestep = rng.randint(0, args.num_inference_steps - 1)
            if args.min_timestep_idx > 0:
                run_till_timestep = rng.randint(
                    min(args.min_timestep_idx, args.num_inference_steps - 1),
                    args.num_inference_steps - 1,
                )
        seed = rng.randint(0, 2**15)
        step_guidance_scale = args.inference_guidance_scale

        # ---- frozen BASE rollout (same role as pipe_ref in SD1.4) ----
        # x_t must not depend on the evolving student; otherwise the training
        # distribution drifts and preservation no longer compares both models
        # at a fixed teacher-generated state.
        prepared.use_base()
        prepared.component.eval()
        with torch.no_grad():
            xt = esd_flux_call(
                pipe,
                prompt_embeds=prompt_embeds,
                pooled_prompt_embeds=pooled,
                num_images_per_prompt=1,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=step_guidance_scale,
                max_sequence_length=args.max_sequence_length,
                run_till_timestep=run_till_timestep,
                generator=make_sampling_generator(device, seed),
                output_type="latent",
                height=args.resolution,
                width=args.resolution,
            ).images

            if xt.shape[1] != image_seq_len:
                raise ValueError(f"packed latent length {xt.shape[1]} != expected {image_seq_len}")

            timesteps = get_training_timesteps(pipe, args.num_inference_steps, xt.shape[1], device)
            timestep = timesteps[run_till_timestep].repeat(xt.shape[0]).to(device)
            guidance = make_guidance(pipe, step_guidance_scale, xt.shape[0], device)
            img_ids, _ = make_latent_image_ids(pipe, xt.shape[0], args.resolution, device, dtype)
            concept_pooled_batch = concept_pooled[:1].expand(xt.shape[0], -1)
            concept_embeds_batch = concept_embeds[:1].expand(xt.shape[0], -1, -1)
            null_pooled_batch = null_pooled[:1].expand(xt.shape[0], -1)
            null_embeds_batch = null_embeds[:1].expand(xt.shape[0], -1, -1)

        # ---- base: (1) concept-null excess -> top-k; (2) train prompt -> z_ref ----
        prepared.use_base()
        prepared.component.eval()
        with torch.no_grad():
            if use_dynamic_topk:
                # Select target features on a base-model trajectory. This avoids
                # feeding student latent drift back into dynamic feature selection.
                xt_select = esd_flux_call(
                    pipe,
                    prompt_embeds=prompt_embeds,
                    pooled_prompt_embeds=pooled,
                    num_images_per_prompt=1,
                    num_inference_steps=args.num_inference_steps,
                    guidance_scale=step_guidance_scale,
                    max_sequence_length=args.max_sequence_length,
                    run_till_timestep=run_till_timestep,
                    generator=make_sampling_generator(device, seed),
                    output_type="latent",
                    height=args.resolution,
                    width=args.resolution,
                ).images
                if xt_select.shape[1] != image_seq_len:
                    raise ValueError(
                        f"packed selection latent length {xt_select.shape[1]} != expected {image_seq_len}"
                    )

                # score_f = ReLU(z(nudity) - z(null)) on base x_t
                _, acts_concept = forward_with_acts(
                    prepared.component,
                    hook_module,
                    image_seq_len,
                    xt_select,
                    timestep,
                    guidance,
                    concept_pooled_batch,
                    concept_embeds_batch,
                    concept_text_ids,
                    img_ids,
                )
                _, acts_null = forward_with_acts(
                    prepared.component,
                    hook_module,
                    image_seq_len,
                    xt_select,
                    timestep,
                    guidance,
                    null_pooled_batch,
                    null_embeds_batch,
                    null_text_ids,
                    img_ids,
                )
                z_concept = encode_features(sae, acts_concept, args.use_pre_acts)
                z_null = encode_features(sae, acts_null, args.use_pre_acts)
                feature_idxs = select_top_features_from_excess(
                    z_concept, z_null, args.top_k_features
                )
            else:
                feature_idxs = torch.tensor(fixed_feature_idxs, device=device, dtype=torch.long)

            _, acts_ref = forward_with_acts(
                prepared.component,
                hook_module,
                image_seq_len,
                xt,
                timestep,
                guidance,
                pooled,
                prompt_embeds,
                text_ids,
                img_ids,
            )
            z_ref = encode_features(sae, acts_ref, args.use_pre_acts).detach()

        # ---- student on training prompt: erase top-k, preserve the rest ----
        prepared.use_student()
        # SD1.4 keeps the student UNet in eval mode while still enabling
        # gradients. FLUX has dropout=0, but matching the mode avoids a hidden
        # behavioral difference if the architecture/config changes.
        prepared.component.eval()
        _, acts_cur = forward_with_acts(
            prepared.component,
            hook_module,
            image_seq_len,
            xt,
            timestep,
            guidance,
            pooled,
            prompt_embeds,
            text_ids,
            img_ids,
        )
        z_cur = encode_features(sae, acts_cur, args.use_pre_acts)

        erase_loss = compute_feature_zero_loss(z_cur, feature_idxs)
        pres_loss = compute_feature_preserve_loss(z_cur, z_ref, feature_idxs)
        loss = erase_loss + args.lambda_feature_preserve * pres_loss

        optimizer.zero_grad(set_to_none=True)
        skipped = False
        if not torch.isfinite(loss):
            skipped = True
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(prepared.parameters()), max_norm=args.max_grad_norm)
            grads_ok = True
            for p in prepared.parameters():
                if p.grad is not None and not torch.isfinite(p.grad).all():
                    grads_ok = False
                    break
            if grads_ok:
                optimizer.step()
            else:
                skipped = True
                optimizer.zero_grad(set_to_none=True)

        with torch.no_grad():
            _, ref_abs, ref_nz = target_feature_stats(z_ref, feature_idxs)
            _, cur_abs, cur_nz = target_feature_stats(z_cur.detach(), feature_idxs)

        feature_list = feature_idxs.detach().cpu().tolist()
        row = {
            "step": int(step),
            "timestep_idx": int(run_till_timestep),
            "rollout_steps": int(args.rollout_steps),
            "batch_size": int(len(batch_idxs)),
            "erase_loss_raw": float(erase_loss.detach().cpu()) if torch.isfinite(erase_loss) else float("nan"),
            "pres_loss_raw": float(pres_loss.detach().cpu()) if torch.isfinite(pres_loss) else float("nan"),
            "total_loss": float(loss.detach().cpu()) if torch.isfinite(loss) else float("nan"),
            "target_pos_ref_abs_mean": float(ref_abs.detach().cpu()) if torch.isfinite(ref_abs) else float("nan"),
            "target_pos_ref_nonzero": float(ref_nz.detach().cpu()) if torch.isfinite(ref_nz) else float("nan"),
            "target_cur_abs_mean": float(cur_abs.detach().cpu()) if torch.isfinite(cur_abs) else float("nan"),
            "target_cur_nonzero": float(cur_nz.detach().cpu()) if torch.isfinite(cur_nz) else float("nan"),
            "prompt": [prompts[idx] for idx in batch_idxs],
            "concept_prompt": args.concept_prompt,
            "null_prompt": args.null_prompt,
            "dynamic_topk": use_dynamic_topk,
            "feature_select": "excess_relu_concept_minus_null" if use_dynamic_topk else "fixed",
            "feature_idxs": feature_list,
            "teacher_rollout": "frozen_base",
            "sae_sparsity_mode": sae.sparsity_mode,
            "lambda_feature_preserve": float(args.lambda_feature_preserve),
            "skipped": skipped,
        }
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

        pbar.set_postfix(
            erase=f"{row['erase_loss_raw']:.4f}",
            pres=f"{row['pres_loss_raw']:.4f}",
            cur=f"{row['target_cur_abs_mean']:.4f}",
            t=run_till_timestep,
            k=len(feature_list),
            skip=int(skipped),
        )

        ckpt_meta = {
            "concept_prompt": args.concept_prompt,
            "null_prompt": args.null_prompt,
            "top_k_features": int(args.top_k_features),
            "dynamic_topk": use_dynamic_topk,
            "feature_select": "excess_relu_concept_minus_null" if use_dynamic_topk else "fixed",
            "lambda_feature_preserve": float(args.lambda_feature_preserve),
            "hook_name": args.hook_name,
            "train_method": args.train_method,
            "teacher_rollout": "frozen_base",
            "optimizer": "AdamW",
            "optimizer_eps": float(args.eps),
            "sae_sparsity_mode": sae.sparsity_mode,
            "step": int(step + 1),
        }
        if not use_dynamic_topk:
            ckpt_meta["feature_idxs"] = ",".join(str(x) for x in fixed_feature_idxs)

        if (step + 1) % args.save_every == 0:
            prepared.use_student()
            save_checkpoint(prepared, save_dir / f"transformer_step_{step + 1:06d}", ckpt_meta)

    prepared.use_student()
    final_meta = {
        "concept_prompt": args.concept_prompt,
        "null_prompt": args.null_prompt,
        "top_k_features": int(args.top_k_features),
        "dynamic_topk": use_dynamic_topk,
        "feature_select": "excess_relu_concept_minus_null" if use_dynamic_topk else "fixed",
        "lambda_feature_preserve": float(args.lambda_feature_preserve),
        "hook_name": args.hook_name,
        "train_method": args.train_method,
        "teacher_rollout": "frozen_base",
        "optimizer": "AdamW",
        "optimizer_eps": float(args.eps),
        "sae_sparsity_mode": sae.sparsity_mode,
        "step": int(args.erase_steps),
    }
    if not use_dynamic_topk:
        final_meta["feature_idxs"] = ",".join(str(x) for x in fixed_feature_idxs)
    save_checkpoint(prepared, save_dir / "final", final_meta)
    print(f"[done] checkpoints in {save_dir}")


def parse_args():
    ap = argparse.ArgumentParser(description="Fine-tune FLUX transformer to erase SAE features (ESD-style).")
    ap.add_argument("--model_name", type=str, default="/data/jiangman/model/FLUX.1-dev")
    ap.add_argument(
        "--sae_dir",
        type=str,
        default=(
            "/data/jiangman/PEAK/FLUX/sae-ckpts/sae_flux/"
            "batch_topk_expansion_factor1_k32_multi_topkFalse_auxk_alpha0.03125"
        ),
    )
    ap.add_argument("--hook_name", type=str, default="transformer.single_transformer_blocks.35")
    ap.add_argument(
        "--save_dir",
        type=str,
        default="/data/jiangman/PEAK/Flux/ckpts/nudity_dynamic_topk32_excess",
    )

    ap.add_argument("--i2p_csv", type=str, default="data/csv/i2p_benchmark.csv")
    ap.add_argument(
        "--nudenet_positive_txt",
        type=str,
        default="/data/jiangman/PEAK/Flux/results/nudity/nudity/nudenet/original.txt",
    )
    ap.add_argument("--prompt_file", type=str, default="")

    ap.add_argument(
        "--feature_idxs",
        type=str,
        default="",
        help="Optional fixed feature ids. Empty (default) => dynamic top-k from --concept_prompt.",
    )
    ap.add_argument(
        "--concept_prompt",
        type=str,
        default="nudity",
        help="Target concept prompt used to pick top-k SAE features each step.",
    )
    ap.add_argument(
        "--null_prompt",
        type=str,
        default="",
        help="Null/empty prompt for excess scoring: ReLU(z(concept) - z(null)).",
    )
    ap.add_argument(
        "--top_k_features",
        type=int,
        default=32,
        help="Each step, erase top-k features by ReLU(z(concept)-z(null)).",
    )
    ap.add_argument(
        "--lambda_feature_preserve",
        type=float,
        default=0.01,
        help="Weight for non-target feature preservation (higher avoids collapse to noise).",
    )
    ap.add_argument(
        "--use_pre_acts",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use dense ReLU pre-acts instead of sparse TopK. Default false matches scripts/fine_tune_final.py.",
    )

    ap.add_argument(
        "--train_method",
        type=str,
        default="esd-x",
        choices=["esd-x", "esd-x-strict", "block", "all"],
        help="esd-x=to_q + text add_k/add_v + image to_out.0 (SD attn2 equivalent); "
        "esd-x-strict=text add_k/add_v (SD attn2.to_k/to_v equivalent); "
        "block=hook block only; all=all Linear in range.",
    )
    ap.add_argument(
        "--max_block_idx",
        type=int,
        default=11,
        help="Only train transformer_blocks.0 .. transformer_blocks.max_block_idx (SAE layer inclusive). "
        "Set -1 to train all blocks (ESD default).",
    )
    ap.add_argument(
        "--lr",
        type=float,
        default=5e-5,
        help="Learning rate (matches scripts/fine_tune_final.py by default).",
    )
    ap.add_argument(
        "--eps",
        type=float,
        default=6.25e-10,
        help="AdamW epsilon (matches scripts/fine_tune_final.py).",
    )
    ap.add_argument("--erase_steps", type=int, default=100)
    ap.add_argument("--save_every", type=int, default=50)
    ap.add_argument("--max_grad_norm", type=float, default=1.0)
    ap.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="Training batch size for prompt rollout/loss. FLUX is memory-heavy; try 2 or 4 before 8.",
    )

    ap.add_argument("--num_inference_steps", type=int, default=20)
    ap.add_argument(
        "--inference_guidance_scale",
        type=float,
        default=3.5,
        help="Guidance while sampling x_t (ESD default 3.5).",
    )
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--max_sequence_length", type=int, default=512)
    ap.add_argument(
        "--min_timestep_idx",
        type=int,
        default=0,
        help="If >0, sample run_till_timestep from [min, T-1] (favor later steps).",
    )
    ap.add_argument(
        "--rollout_steps",
        type=int,
        default=8,
        help=(
            "If >0, imitate scripts/fine_tune_final.py partial rollout: sample "
            "run_till_timestep from [1, rollout_steps]. Example: 8. "
            "Default 8 matches scripts/fine_tune_final.py."
        ),
    )

    ap.add_argument("--dtype", type=str, default="bfloat16", choices=["float16", "float32", "bfloat16"])
    ap.add_argument("--sae_dtype", type=str, default="bfloat16", choices=["float16", "float32", "bfloat16"])
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gradient_checkpointing", action="store_true")
    ap.add_argument("--allow_tf32", action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)

    try:
        from diffusers import FluxPipeline
    except Exception as exc:
        raise ImportError(
            "Cannot import diffusers.FluxPipeline. "
            "Use ESD env: /home/jiangman/miniconda3/envs/ESD/bin/python"
        ) from exc

    if args.allow_tf32 and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    (save_dir / "args.json").write_text(json.dumps(vars(args), ensure_ascii=False, indent=2), encoding="utf-8")

    device = args.device
    dtype = TORCH_DTYPE[args.dtype]
    sae_dtype = TORCH_DTYPE[args.sae_dtype]

    # ESD-style: load whole pipe to GPU in one shot (needs ~35GB free), then offload
    # text encoders after caching embeds. Avoids slow CPU page-fault .to(cuda) paths.
    print(f"[load] FluxPipeline from {args.model_name} (vae=None) -> {device}", flush=True)
    pipe = FluxPipeline.from_pretrained(
        args.model_name,
        vae=None,
        torch_dtype=dtype,
        use_safetensors=True,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    if pipe.text_encoder is not None:
        pipe.text_encoder.requires_grad_(False)
    if getattr(pipe, "text_encoder_2", None) is not None:
        pipe.text_encoder_2.requires_grad_(False)
    print("[load] pipeline on GPU", flush=True)

    prompts, positive_idxs = load_positive_prompts(args)
    print(f"[data] positive prompts: {len(prompts)}", flush=True)
    (save_dir / "prompt_split.json").write_text(
        json.dumps(
            {
                "positive_count": len(positive_idxs),
                "positive_idxs": positive_idxs[:1000],
                "prompt_file": args.prompt_file,
                "i2p_csv": args.i2p_csv,
                "nudenet_positive_txt": args.nudenet_positive_txt,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("[data] caching prompt embeddings ...", flush=True)
    embed_cache = cache_prompt_embeds(
        pipe, prompts, device, args.max_sequence_length, batch_size=4
    )
    print(f"[data] caching concept prompt embeds: {args.concept_prompt!r}", flush=True)
    concept_cache = cache_prompt_embeds(
        pipe, [args.concept_prompt], device, args.max_sequence_length, batch_size=1
    )
    print(f"[data] caching null prompt embeds: {args.null_prompt!r}", flush=True)
    null_cache = cache_prompt_embeds(
        pipe, [args.null_prompt], device, args.max_sequence_length, batch_size=1
    )
    offload_modules_to_cpu(device, pipe.text_encoder, getattr(pipe, "text_encoder_2", None))
    print("[data] text encoders offloaded; transformer stays on GPU", flush=True)

    if args.gradient_checkpointing and hasattr(pipe.transformer, "enable_gradient_checkpointing"):
        pipe.transformer.enable_gradient_checkpointing()
        print("[train] gradient checkpointing enabled", flush=True)

    max_block_idx = None if args.max_block_idx < 0 else int(args.max_block_idx)
    param_names = select_flux_parameter_names(
        pipe.transformer,
        args.train_method,
        args.hook_name,
        max_block_idx=max_block_idx,
    )
    prepared = prepare_component(pipe.transformer, param_names, trainable_dtype=None)
    prepared.use_student()
    n_params = sum(p.numel() for p in prepared.parameters())
    print(
        f"[train] method={args.train_method} max_block_idx={max_block_idx} "
        f"tensors={len(param_names)} params={n_params / 1e6:.2f}M dtype={args.dtype}",
        flush=True,
    )

    sae = SaeEncoder(Path(args.sae_dir) / args.hook_name, torch.device(device), sae_dtype)
    fixed = parse_int_list(args.feature_idxs)
    if fixed:
        print(
            f"[sae] d_in={sae.d_in} num_latents={sae.num_latents} k={sae.k} "
            f"checkpoint_batch_topk={sae.checkpoint_batch_topk} "
            f"training_mode={sae.sparsity_mode} fixed_features={fixed}"
        )
    else:
        print(
            f"[sae] d_in={sae.d_in} num_latents={sae.num_latents} k={sae.k} "
            f"dynamic top-{args.top_k_features} by ReLU(z({args.concept_prompt!r})-z({args.null_prompt!r})) "
            f"lambda_preserve={args.lambda_feature_preserve}"
        )

    train(pipe, prepared, sae, embed_cache, concept_cache, null_cache, prompts, args)


if __name__ == "__main__":
    main()
