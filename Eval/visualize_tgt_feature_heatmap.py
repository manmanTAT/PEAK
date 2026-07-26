import math
import os

import matplotlib.cm as cm
import numpy as np
import torch
import torch.nn.functional as F

from SAE.sae import Sae


def parse_int_list(x):
    if x is None:
        return None
    x = str(x).strip()
    if x == "":
        return None
    return [int(v.strip()) for v in x.split(",") if v.strip() != ""]


def load_sae(args, device, dtype):
    if args.sae_path:
        sae_path = args.sae_path
    else:
        sae_path = os.path.join(args.sae_dir, args.hook_name)
    sae = Sae.load_from_disk(sae_path, device=device, decoder=True).eval().to(dtype=dtype)
    sae.cfg.batch_topk = False
    sae.cfg.sample_topk = False
    for param in sae.parameters():
        param.requires_grad_(False)
    return sae


def normalize_heatmap(x, eps=1e-8):
    x = x.clamp(min=0)
    vmax = x.max()
    if vmax <= eps:
        return torch.zeros_like(x)
    return x / (vmax + eps)


def feature_map_to_2d(values):
    positions = values.numel()
    side = int(math.sqrt(positions))
    if side * side == positions:
        return values.reshape(side, side), "square"
    return values.reshape(1, positions), "flat_1d"


def make_overlay(base_img, heatmap_2d, alpha=0.55, threshold=0.15, gamma=1.8):
    base = np.array(base_img.convert("RGB")).astype(np.float32) / 255.0
    img_h, img_w = base.shape[:2]
    heat = F.interpolate(
        heatmap_2d[None, None],
        size=(img_h, img_w),
        mode="bilinear",
        align_corners=False,
    )[0, 0]
    heat = normalize_heatmap(heat)
    heat_np = heat.detach().cpu().numpy()
    heat_rgb = cm.jet(heat_np)[..., :3]
    visible = torch.where(heat >= threshold, heat, torch.zeros_like(heat)).pow(gamma)
    alpha_map = (alpha * visible.detach().cpu().numpy())[..., None]
    overlay = (1.0 - alpha_map) * base + alpha_map * heat_rgb
    return np.clip(overlay, 0.0, 1.0)


def encode_cached_step(sae, acts_step):
    with torch.no_grad():
        z_flat = sae.encode_sparse(acts_step.to(device=sae.device, dtype=sae.dtype))
    batch_size, positions, _ = acts_step.shape
    assert z_flat.shape[0] == batch_size * positions, (
        f"z first dim {z_flat.shape[0]} != B*P {batch_size * positions}"
    )
    return z_flat.reshape(batch_size, positions, -1).detach().float().cpu()
