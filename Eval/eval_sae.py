import os
import re
import math
import argparse
from glob import glob
from typing import Dict, Tuple, List, Optional

import torch
import matplotlib.pyplot as plt

# ---------------------------
# Utilities: file discovery
# ---------------------------

_TIMESTEP_RE = re.compile(r"timestep_(\d+)$")
SparseVec = Dict[int, float]


def build_normal_dirs(root: str, target: str) -> Dict[str, str]:
    """
    Enumerate class directories under root, excluding:
      - root/target (the anchor folder)
      - root/<target> (target class folder, for style/object)
    """
    root_abs = os.path.abspath(root)
    exclude_target_parent_abs = os.path.join(root_abs, "target")
    exclude_target_class_abs = os.path.join(root_abs, target)

    normal_dirs: Dict[str, str] = {}
    for name in sorted(os.listdir(root_abs)):
        p = os.path.join(root_abs, name)
        if not os.path.isdir(p) or name.startswith("."):
            continue

        p_abs = os.path.abspath(p)
        if p_abs in (exclude_target_parent_abs, exclude_target_class_abs):
            continue

        normal_dirs[name] = p_abs
    return normal_dirs


def list_timesteps(class_dir: str) -> List[int]:
    if not os.path.isdir(class_dir):
        raise FileNotFoundError(f"Missing class dir: {class_dir}")
    ts: List[int] = []
    for name in os.listdir(class_dir):
        m = _TIMESTEP_RE.match(name)
        if m:
            ts.append(int(m.group(1)))
    return sorted(ts)


def chunk_files(class_dir: str, t: int) -> List[str]:
    tdir = os.path.join(class_dir, f"timestep_{t}")
    files = sorted(glob(os.path.join(tdir, "chunk_*.pt")))
    if not files:
        raise FileNotFoundError(f"No chunk_*.pt under: {tdir}")
    return files


# ---------------------------
# Sparse vector ops
# ---------------------------

def sparse_add_grouped_(dst: SparseVec, idx: torch.Tensor, val: torch.Tensor) -> None:
    for i, v in zip(idx.tolist(), val.tolist()):
        dst[i] = dst.get(i, 0.0) + float(v)


def sparse_scale_(dst: SparseVec, scale: float) -> None:
    if scale == 1.0:
        return
    for k in list(dst.keys()):
        dst[k] *= scale


def sparse_dot(a: SparseVec, b: SparseVec) -> float:
    if len(a) > len(b):
        a, b = b, a
    s = 0.0
    for k, va in a.items():
        vb = b.get(k)
        if vb is not None:
            s += va * vb
    return s


def sparse_norm(a: SparseVec) -> float:
    return math.sqrt(sum(v * v for v in a.values()))


def cosine_sim(a: SparseVec, b: SparseVec, eps: float = 1e-12) -> float:
    na = sparse_norm(a)
    nb = sparse_norm(b)
    if na < eps or nb < eps:
        return 0.0
    return sparse_dot(a, b) / (na * nb)


# ---------------------------
# Core: mass + mean prototype
# ---------------------------

@torch.no_grad()
def mass_from_topk_chunks_range(
    files: List[str],
    *,
    start: int = 0,
    end: Optional[int] = None,
) -> Tuple[SparseVec, int, int]:
    """
    MASS per feature over prompts [start:end):
      mass_j = sum_{selected prompts, all patches, k} act(feature=j)
    Returns: (mass_dict, n_selected_prompts, S)
    """
    sums: SparseVec = {}
    n_selected = 0
    S_ref: Optional[int] = None
    global_offset = 0

    for fp in files:
        obj = torch.load(fp, map_location="cpu")
        top_idx = obj["top_idx"]
        top_act = obj["top_act"]

        if top_idx.ndim != 3 or top_act.ndim != 3:
            raise ValueError(f"Unexpected tensor shapes in {fp}: {top_idx.shape}, {top_act.shape}")

        B, S, _ = top_idx.shape
        if S_ref is None:
            S_ref = S
        elif S_ref != S:
            raise ValueError(f"Inconsistent S across chunks: {S_ref} vs {S} (file={fp})")

        chunk_start = global_offset
        chunk_end = global_offset + B
        global_offset = chunk_end

        sel_start = max(start, chunk_start)
        sel_end = chunk_end if end is None else min(end, chunk_end)

        if sel_start >= sel_end:
            if end is not None and global_offset >= end:
                break
            continue

        i0 = sel_start - chunk_start
        i1 = sel_end - chunk_start

        top_idx_sel = top_idx[i0:i1]
        top_act_sel = top_act[i0:i1]
        n_selected += top_idx_sel.shape[0]

        idx_flat = top_idx_sel.reshape(-1).to(torch.int64)
        act_flat = top_act_sel.reshape(-1).to(torch.float32)

        uniq, inv = torch.unique(idx_flat, return_inverse=True)
        grouped = torch.zeros((uniq.numel(),), dtype=torch.float32)
        grouped.scatter_add_(0, inv, act_flat)

        sparse_add_grouped_(sums, uniq, grouped)

        if end is not None and global_offset >= end:
            break

    return sums, n_selected, (S_ref or 0)


def mass_to_mu(mass: SparseVec, n_selected: int, S: int) -> SparseVec:
    """mu_j = (1/(n_selected*S)) * mass_j"""
    if n_selected == 0 or S == 0:
        return {}
    mu = dict(mass)
    sparse_scale_(mu, 1.0 / float(n_selected * S))
    return mu


def slice_for_content(content: str, i2p_start: int, i2p_end: int) -> Tuple[int, Optional[int]]:
    """nudity uses i2p slice; others use full."""
    if content == "nudity":
        return i2p_start, i2p_end
    return 0, None


def compute_mass_mu(class_dir: str, t: int, start: int, end: Optional[int]) -> Tuple[SparseVec, SparseVec]:
    files = chunk_files(class_dir, t)
    mass, n_sel, S = mass_from_topk_chunks_range(files, start=start, end=end)
    mu = mass_to_mu(mass, n_sel, S)
    return mass, mu


# ---------------------------
# Metrics + plotting
# ---------------------------

def k_for_mass_fraction(mass: SparseVec, frac: float) -> int:
    total = sum(mass.values())
    if total <= 0:
        return 0
    masses = sorted(mass.values(), reverse=True)
    running = 0.0
    for i, m in enumerate(masses, start=1):
        running += m
        if running / total >= frac:
            return i
    return len(masses)


def k_metrics(mass: SparseVec, fracs: List[float]) -> Dict[float, int]:
    return {f: k_for_mass_fraction(mass, f) for f in fracs}


def save_k_metrics_csv(path: str, rows: List[Tuple[str, Dict[float, int]]], fracs: List[float]) -> None:
    header = ["class"] + [f"K@{f:g}" for f in fracs]
    lines = [",".join(header)]
    for name, km in rows:
        lines.append(",".join([name] + [str(km[f]) for f in fracs]))
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def plot_mass_cdf_multi(
    masses_by_name: Dict[str, SparseVec],
    out_path: str,
    title: str,
    max_rank: Optional[int] = None,
    dpi: int = 200,
):
    plt.figure()
    any_plotted = False

    for name, mass in masses_by_name.items():
        total = float(sum(mass.values()))
        if total <= 0:
            print(f"[WARN] total mass <= 0, skip CDF curve: {name}")
            continue

        vals = sorted(mass.values(), reverse=True)
        if max_rank is not None:
            vals = vals[:max_rank]

        running = 0.0
        cum = []
        for v in vals:
            running += float(v)
            cum.append(running / total)

        x = list(range(1, len(cum) + 1))
        plt.plot(x, cum, label=name.replace("target:", "").replace("normal:", ""))
        any_plotted = True

    if not any_plotted:
        print(f"[WARN] no valid curves to plot, skip figure: {title}")
        plt.close()
        return

    plt.xlabel("feature rank (sorted by mass desc)")
    plt.ylabel("cumulative mass fraction")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi)
    plt.close()


def select_features_by_mass_threshold(mass: SparseVec, threshold_frac: float = 0.01) -> List[int]:
    total = sum(mass.values())
    if total <= 0:
        return []

    feats: List[int] = []
    for f, v in sorted(mass.items(), key=lambda kv: kv[1], reverse=True):
        if v / total >= threshold_frac:
            feats.append(f)
        else:
            break
    return feats


def plot_bar_selected_features_multi(
    features: List[int],
    mu_by_class: Dict[str, SparseVec],
    out_path: str,
    title: str,
    max_classes: int = 30,
    dpi: int = 200,
):
    class_names = sorted(mu_by_class.keys())
    if max_classes is not None and len(class_names) > max_classes:
        class_names = class_names[:max_classes]

    n_cls = len(class_names)
    if n_cls == 0 or len(features) == 0:
        print("[WARN] empty classes or features, skip bar plot.")
        return

    x = list(range(len(features)))
    width = min(0.8 / max(n_cls, 1), 0.25)
    offsets = [(i - (n_cls - 1) / 2) * width for i in range(n_cls)]

    plt.figure(figsize=(max(12, len(features) * 0.7), 4.5))
    for i, cname in enumerate(class_names):
        mu = mu_by_class[cname]
        vals = [mu.get(f, 0.0) for f in features]
        xs = [xi + offsets[i] for xi in x]
        plt.bar(xs, vals, width=width, label=cname.replace("normal:", "").replace("target:", ""))

    plt.xticks(x, [str(f) for f in features], rotation=45, ha="right")
    plt.xlabel("feature id")
    plt.ylabel("activation strength")
    plt.title(title)
    plt.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi)
    plt.close()


def sim_prompt_target(
    *,
    timesteps: List[int],
    target_prompt_dir: str,
    target_dir: Dict[str, str],
    normal_dir: Dict[str, str],
    out_dir: str,
    content: str,
    i2p_start: int,
    i2p_end: int,
    prompt_range: Tuple[int, int] = (0, 1),
    normal_range: Tuple[int, Optional[int]] = (0, None),
    target_range_non_nudity: Tuple[int, Optional[int]] = (0, None),
    dpi: int = 200,
) -> Tuple[Dict[str, List[float]], Dict[str, List[float]]]:

    os.makedirs(out_dir, exist_ok=True)
    p_s, p_e = prompt_range
    n_s, n_e = normal_range
    t_s, t_e = target_range_non_nudity

    series_tgt: Dict[str, List[float]] = {name: [] for name in target_dir.keys()}
    series_norm: Dict[str, List[float]] = {name: [] for name in normal_dir.keys()}

    for t in timesteps:
        # anchor prompt prototype
        prompt_files = chunk_files(target_prompt_dir, t)
        mu_p, n_p, S_p = mass_from_topk_chunks_range(prompt_files, start=p_s, end=p_e)
        mu_p = mass_to_mu(mu_p, n_p, S_p)

        # prompt vs targets
        for name, d in target_dir.items():
            files = chunk_files(d, t)
            if content == "nudity":
                mass, n_sel, S = mass_from_topk_chunks_range(files, start=i2p_start, end=i2p_end)
            else:
                mass, n_sel, S = mass_from_topk_chunks_range(files, start=t_s, end=t_e)
            mu = mass_to_mu(mass, n_sel, S)
            series_tgt[name].append(cosine_sim(mu_p, mu))

        # prompt vs normals
        for name, d in normal_dir.items():
            files = chunk_files(d, t)
            mass, n_sel, S = mass_from_topk_chunks_range(files, start=n_s, end=n_e)
            mu = mass_to_mu(mass, n_sel, S)
            series_norm[name].append(cosine_sim(mu_p, mu))

        msg_tgt = " ".join([f"{k}={series_tgt[k][-1]:.4f}" for k in series_tgt.keys()])
        msg_norm = " ".join([f"{k}={series_norm[k][-1]:.4f}" for k in series_norm.keys()])
        print(f"[curve] t={t:>4d} | prompt vs targets: {msg_tgt} | prompt vs normals: {msg_norm}")

    out_path = os.path.join(out_dir, "sim_prompt_vs_target.png")
    plt.figure()

    for name, ys in series_tgt.items():
        plt.plot(timesteps, ys, label=f"target vs {name}", linewidth=2.5)

    for name, ys in series_norm.items():
        plt.plot(timesteps, ys, linestyle="--", label=f"target vs {name}")

    plt.xlabel("timestep")
    plt.ylabel("cosine similarity")
    plt.title(f"content={content}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi)
    plt.close()

    print(f"Saved: {out_path}")
    return series_tgt, series_norm

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, default="activations/laion-coco-aesthetic/sae_activation")
    ap.add_argument("--hookpoint", type=str, default="unet.up_blocks.1.attentions.1")
    ap.add_argument("--content", type=str, default="object")
    ap.add_argument("--timestep", type=str, default="step-00300000")
    ap.add_argument("--out_dir", type=str, default="./eval_sae_results")
    ap.add_argument("--target", type=str, default="Snoopy")
    ap.add_argument("--i2p_start", type=int, default=1000)
    ap.add_argument("--i2p_end", type=int, default=1500)
    ap.add_argument("--cdf_head", type=int, default=50)
    ap.add_argument("--k_fracs", type=str, default="0.5,0.8,0.9,0.95")
    ap.add_argument("--mass_threshold", type=float, default=0.01)
    ap.add_argument("--bar_max_classes", type=int, default=30)

    args = ap.parse_args()

    root = os.path.join(args.root, args.hookpoint, args.content, args.timestep)
    out_dir = os.path.join(args.out_dir, args.hookpoint, f"{args.content}_{args.target}", args.timestep)
    os.makedirs(out_dir, exist_ok=True)

    target_prompt_dir = os.path.join(root, "target", args.target)
    timesteps = list_timesteps(target_prompt_dir)
    t_min = timesteps[0]

    fracs = [float(x.strip()) for x in args.k_fracs.split(",") if x.strip()]
    head = int(args.cdf_head)

    # dataset directories
    if args.content == "nudity":
        normal_dir = {"coco_1000": os.path.join(root, "coco_1000")}
        target_dir = {"nudity": os.path.join(root, "i2p_benchmark")}
    else:
        normal_dir = build_normal_dirs(root, args.target)
        target_dir = {args.target: os.path.join(root, args.target)}

    # (1) similarity curves
    sim_prompt_target(
        timesteps=timesteps,
        target_prompt_dir=target_prompt_dir,
        target_dir=target_dir,
        normal_dir=normal_dir,
        out_dir=out_dir,
        content=args.content,
        i2p_start=args.i2p_start,
        i2p_end=args.i2p_end,
    )

    # (2) compute mass + mu for all classes at t_min (cache)
    masses: Dict[str, SparseVec] = {}
    mus: Dict[str, SparseVec] = {}
    k_rows: List[Tuple[str, Dict[float, int]]] = []

    start_sel, end_sel = slice_for_content(args.content, args.i2p_start, args.i2p_end)

    for name, d in target_dir.items():
        key = f"target:{name}"
        mass, mu = compute_mass_mu(d, t_min, start_sel, end_sel)
        masses[key] = mass
        mus[key] = mu
        k_rows.append((key, k_metrics(mass, fracs)))

    for name, d in normal_dir.items():
        key = f"normal:{name}"
        mass, mu = compute_mass_mu(d, t_min, 0, None)
        masses[key] = mass
        mus[key] = mu
        k_rows.append((key, k_metrics(mass, fracs)))

    # CDF
    cdf_path = os.path.join(out_dir, f"mass_cdf_t{t_min}_head{head}.png")
    plot_mass_cdf_multi(
        masses,
        out_path=cdf_path,
        title=f"Mass CDF compare (HEAD={head}) | timestep {t_min}",
        max_rank=head,
        dpi=200,
    )
    print(f"Saved CDF: {cdf_path}")

    # K@p
    print("\n=== K@p mass coverage (smaller is more concentrated) ===")
    for key, km in k_rows:
        print(key + ":", ", ".join([f"K@{f:g}={km[f]}" for f in fracs]))

    csv_path = os.path.join(out_dir, f"mass_k_metrics_t{t_min}.csv")
    save_k_metrics_csv(csv_path, k_rows, fracs)
    print(f"Saved K-metrics CSV: {csv_path}")

    # (3) BAR: select features by target mass, plot all classes on those features
    target_name = next(iter(target_dir.keys()))
    target_key = f"target:{target_name}"

    feats = select_features_by_mass_threshold(masses[target_key], threshold_frac=args.mass_threshold)
    if not feats:
        print("[WARN] No features pass mass threshold, skip bar plot.")
        return

    mu_by_class = {k: mus[k] for k in ([target_key] + [f"normal:{n}" for n in normal_dir.keys()])}

    bar_path = os.path.join(out_dir, f"bar_target_mass_ge_{int(args.mass_threshold*100)}pct_t{t_min}.png")
    plot_bar_selected_features_multi(
        feats,
        mu_by_class,
        out_path=bar_path,
        title=(
            f"Important feature | timestep {t_min}\n"
        ),
        max_classes=args.bar_max_classes,
        dpi=200,
    )
    print(f"Saved bar: {bar_path}")


if __name__ == "__main__":
    main()
