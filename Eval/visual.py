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
import math
import argparse
from glob import glob
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image

"""
python scripts/visual.py \
    --img_dir /data/jiangman/SAeUron/data/img_timesteps/Snoopy \
    --act_dir /data/jiangman/SAeUron/activations/laion-coco-aesthetic/sae_activation/unet.up_blocks.1.attentions.1/object/step-00300000/Snoopy \
    --out_dir /data/jiangman/SAeUron/data/overlay_out/Snoopy \
    --top_n 5 \
    --cov_max 0.99 \
    --viz_sample_index 0 \
    --target_root /data/jiangman/SAeUron/activations/laion-coco-aesthetic/sae_activation/unet.up_blocks.1.attentions.1/object/step-00300000 \
    --concept Snoopy
"""

import os
import re
import math
import argparse
from glob import glob
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image

TIMESTEP_RE = re.compile(r"timestep_(\d+)")

def parse_timestep_from_filename(name: str) -> int:
    m = TIMESTEP_RE.search(name)
    if not m:
        raise ValueError(f"Cannot parse timestep from filename: {name}")
    return int(m.group(1))

def list_timestep_images(img_dir: str) -> List[Tuple[int, str]]:
    imgs = []
    for fn in sorted(os.listdir(img_dir)):
        if not fn.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
            continue
        t = parse_timestep_from_filename(fn)
        imgs.append((t, os.path.join(img_dir, fn)))
    if not imgs:
        raise FileNotFoundError(f"No timestep images found in: {img_dir}")
    return imgs

def chunk_files(timestep_dir: str) -> List[str]:
    files = sorted(glob(os.path.join(timestep_dir, "chunk_*.pt")))
    if not files:
        raise FileNotFoundError(f"No chunk_*.pt under: {timestep_dir}")
    return files

def infer_hw_from_s(S: int) -> Tuple[int, int]:
    r = int(math.isqrt(S))
    if r * r == S:
        return r, r
    raise ValueError(f"S={S} is not a perfect square; pass a square-grid activation.")

@torch.no_grad()
def mean_activation_from_files(files: List[str]) -> Tuple[Dict[int, float], int, int]:
    """
    用 top-k 稀疏激活近似 μ(i,t,D):
      mu[i] = sum(top_act where feature=i) / (N * S)
    返回:
      mu_dict, N(total_samples), S(num_patches)
    """
    mass: Dict[int, float] = {}
    total_samples = 0
    S_ref: Optional[int] = None

    for fp in files:
        obj = torch.load(fp, map_location="cpu")
        top_idx = obj["top_idx"]  # [B,S,K]
        top_act = obj["top_act"]  # [B,S,K]
        B, S, K = top_idx.shape

        if S_ref is None:
            S_ref = S
        elif S_ref != S:
            raise ValueError(f"Inconsistent S across chunks: {S_ref} vs {S} ({fp})")

        total_samples += B

        idx_flat = top_idx.reshape(-1).to(torch.int64)
        act_flat = top_act.reshape(-1).to(torch.float32)

        uniq, inv = torch.unique(idx_flat, return_inverse=True)
        grouped = torch.zeros((uniq.numel(),), dtype=torch.float32)
        grouped.scatter_add_(0, inv, act_flat)

        for u, g in zip(uniq.tolist(), grouped.tolist()):
            mass[u] = mass.get(u, 0.0) + float(g)

    S_final = int(S_ref or 0)
    denom = max(1, total_samples * S_final)
    mu = {fid: mv / float(denom) for fid, mv in mass.items()}
    return mu, total_samples, S_final

@torch.no_grad()
def coverage_from_files(files: List[str]) -> Tuple[Dict[int, float], int]:
    """
    coverage(fid) = (#(sample,patch) where fid appears in top-k) / (N * S)
    返回: cov_dict, S
    """
    count: Dict[int, int] = {}
    total_samples = 0
    S_ref: Optional[int] = None

    for fp in files:
        obj = torch.load(fp, map_location="cpu")
        top_idx = obj["top_idx"]  # [B,S,K]
        B, S, K = top_idx.shape

        if S_ref is None:
            S_ref = S
        elif S_ref != S:
            raise ValueError(f"Inconsistent S across chunks: {S_ref} vs {S} ({fp})")

        total_samples += B

        flat = top_idx.reshape(-1, K)  # [B*S, K]

        # 去重：每个 (sample,patch) 内重复 feature 只算一次
        flat_sorted, _ = torch.sort(flat, dim=1)
        dup = flat_sorted[:, 1:] == flat_sorted[:, :-1]
        keep = torch.ones_like(flat_sorted, dtype=torch.bool)
        keep[:, 1:] = ~dup
        kept = flat_sorted[keep]  # 1D

        uniq, cnt = torch.unique(kept, return_counts=True)
        for u, c in zip(uniq.tolist(), cnt.tolist()):
            count[u] = count.get(u, 0) + int(c)

    S_final = int(S_ref or 0)
    denom = max(1, total_samples * S_final)
    cov = {fid: c / float(denom) for fid, c in count.items()}
    return cov, S_final

def score_select_ranked(
    *,
    files_dc: List[str],
    files_dnotc: List[str],
    delta: float = 1e-8,
) -> List[Tuple[int, float]]:
    """
    返回按 score 降序排列的 (fid, score)
    score = mu_c/sum(mu_c) - mu_notc/sum(mu_notc)
    """
    mu_c, _, _ = mean_activation_from_files(files_dc)
    mu_o, _, _ = mean_activation_from_files(files_dnotc)

    sum_c = sum(mu_c.values()) + delta
    sum_o = sum(mu_o.values()) + delta

    all_fids = set(mu_c.keys()) | set(mu_o.keys())

    scored = []
    for fid in all_fids:
        p_c = mu_c.get(fid, 0.0) / sum_c
        p_o = mu_o.get(fid, 0.0) / sum_o
        scored.append((fid, p_c - p_o))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored

@torch.no_grad()
def load_sample_topk(files: List[str], sample_index: int) -> Tuple[torch.Tensor, torch.Tensor]:
    offset = 0
    for fp in files:
        obj = torch.load(fp, map_location="cpu")
        top_idx = obj["top_idx"]
        top_act = obj["top_act"]
        B = top_idx.shape[0]
        if offset <= sample_index < offset + B:
            i = sample_index - offset
            return top_idx[i].to(torch.int64), top_act[i].to(torch.float32)
        offset += B
    raise IndexError(f"sample_index={sample_index} out of range (total={offset}).")

def feature_patch_map(top_idx: torch.Tensor, top_act: torch.Tensor, fid: int, H: int, W: int) -> np.ndarray:
    mask = (top_idx == int(fid))
    per_patch = (top_act * mask.to(top_act.dtype)).sum(dim=-1)  # [S]
    arr = per_patch.cpu().numpy().reshape(H, W)
    arr[arr < 0] = 0.0
    return arr

def normalize01(x: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    mx = float(x.max())
    if mx < eps:
        return np.zeros_like(x, dtype=np.float32)
    return (x / mx).astype(np.float32)

def resize_nearest(x01: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    pil = Image.fromarray((x01 * 255.0).astype(np.uint8))
    pil = pil.resize((out_w, out_h), resample=Image.NEAREST)
    return (np.asarray(pil).astype(np.float32) / 255.0)

def save_overlay(out_path: str, base_img: np.ndarray, act01_img: np.ndarray, title: str, alpha: float, thr: float, dpi: int):
    if thr > 0:
        act01_img = np.where(act01_img >= thr, act01_img, 0.0).astype(np.float32)

    cmap = plt.get_cmap("jet")
    rgba = cmap(act01_img)
    rgba[..., 3] = act01_img * alpha

    plt.figure(figsize=(3.3, 3.3))
    plt.imshow(base_img)
    plt.imshow(rgba, interpolation="nearest")
    plt.axis("off")
    if title:
        plt.title(title, fontsize=9)
    plt.tight_layout(pad=0.05)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=dpi)
    plt.close()

def main():
    ap = argparse.ArgumentParser("Auto timestep -> score select -> coverage filter -> overlay -> save timestep/{feature}.png")

    ap.add_argument("--img_dir", type=str, required=True)
    ap.add_argument("--act_dir", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)

    ap.add_argument("--top_n", type=int, default=6)
    ap.add_argument("--cov_max", type=float, default=0.90)
    ap.add_argument("--viz_sample_index", type=int, default=0)

    ap.add_argument("--alpha", type=float, default=0.65)
    ap.add_argument("--thr", type=float, default=0.0)
    ap.add_argument("--dpi", type=int, default=200)

    ap.add_argument("--target_root", type=str, required=True)
    ap.add_argument("--concept", type=str, required=True)
    ap.add_argument("--delta", type=float, default=1e-8)

    # 关键新增：从 score 的更大池子里再过滤 coverage，保证 cov_max 真正生效
    ap.add_argument("--pool_mult", type=int, default=10, help="score top-(top_n*pool_mult) then coverage-filter then take top_n")

    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    timestep_imgs = list_timestep_images(args.img_dir)

    for t, img_path in timestep_imgs:
        # 这份 files 用于可视化（target 的 SAE topk）
        t_dir = os.path.join(args.act_dir, f"timestep_{t}")
        files_vis = chunk_files(t_dir)

        base = np.asarray(Image.open(img_path).convert("RGB"))
        H_img, W_img = base.shape[0], base.shape[1]

        # Dc
        dc_dir = os.path.join(args.target_root, args.concept, f"timestep_{t}")
        files_dc = chunk_files(dc_dir)

        # Dnotc = union of others
        other_files = []
        for name in sorted(os.listdir(args.target_root)):
            if name == args.concept or name == "target":
                continue
            cand = os.path.join(args.target_root, name, f"timestep_{t}")
            if os.path.isdir(cand):
                other_files.extend(chunk_files(cand))
        if len(other_files) == 0:
            raise RuntimeError(f"No D¬c data found at timestep_{t} under {args.target_root} (excluding {args.concept}).")

        # (A) score 排序（先拿一个更大的池子）
        ranked = score_select_ranked(files_dc=files_dc, files_dnotc=other_files, delta=args.delta)
        top_pool = ranked[: max(1, args.top_n * args.pool_mult)]

        # (B) coverage 过滤：这里用 Dc 的 coverage（你也可以改成 Dc∪D¬c）
        cov_dc, S = coverage_from_files(files_dc)

        # 过滤并保留 score 顺序
        top_feats = [fid for fid, _ in top_pool if cov_dc.get(fid, 0.0) <= args.cov_max]

        # 截断到 top_n；如果仍不足，降级策略：继续往后扫 ranked（保持 score 顺序）
        if len(top_feats) < args.top_n:
            for fid, _ in ranked[len(top_pool):]:
                if cov_dc.get(fid, 0.0) <= args.cov_max and fid not in top_feats:
                    top_feats.append(fid)
                if len(top_feats) >= args.top_n:
                    break

        # 如果还不够（极端情况：cov_max 太小），就放宽 coverage（否则你永远没图）
        if len(top_feats) < args.top_n:
            top_feats = [fid for fid, _ in ranked[:args.top_n]]

        H, W = infer_hw_from_s(S)

        top_feats = top_feats[: args.top_n]
        top_idx, top_act = load_sample_topk(files_vis, args.viz_sample_index)

        out_t_dir = os.path.join(args.out_dir, f"timestep_{t}")
        os.makedirs(out_t_dir, exist_ok=True)

        for fid in top_feats:
            patch = feature_patch_map(top_idx, top_act, fid, H, W)
            patch01 = normalize01(patch)
            act01_img = resize_nearest(patch01, H_img, W_img)

            out_path = os.path.join(out_t_dir, f"{fid}.png")
            save_overlay(
                out_path,
                base_img=base,
                act01_img=act01_img,
                title=f"timestep={t} | feature={fid} | cov={cov_dc.get(fid,0.0):.3f}",
                alpha=args.alpha,
                thr=args.thr,
                dpi=args.dpi,
            )

        print(f"[OK] timestep={t}: saved {len(top_feats)} overlays -> {out_t_dir}")

if __name__ == "__main__":
    main()
