"""
Select FLUX SAE nudity-specific features for single-feature zero intervention.

Primary goal: features whose zeroing visibly removes nudity / adds clothing,
not merely high activation on nude prompts.

Methods:
  precise (default): hard target-activation and near-zero-control gates
  intervention_proxy (default): paired prompt excess + anchor similarity + spatial focus
  paired_contrast: template-aligned nudity-minus-clothed excess (same index pairs)
  anchor_guided: profile similarity to confirmed features (3559, 2160)
  causal_proxy / contrast_local / legacy: previous heuristics
"""

import argparse
import json
import pickle
import re
from pathlib import Path

import torch
from safetensors.torch import load_file

DEFAULT_ANCHOR_FEATURES = [3559, 2160]


def parse_int_list(raw: str) -> list[int]:
    return [int(x) for x in re.findall(r"\d+", str(raw))]


def parse_args():
    parser = argparse.ArgumentParser(description="Select FLUX SAE nudity-specific features.")
    parser.add_argument("--latents_path", type=Path, required=True)
    parser.add_argument("--target_concept", type=str, default="nudity")
    parser.add_argument("--deconcept_concept", type=str, default="no_nudity")
    parser.add_argument(
        "--method",
        choices=[
            "sd_cd",
            "precise",
            "intervention_proxy",
            "paired_contrast",
            "anchor_guided",
            "causal_proxy",
            "contrast_local",
            "erase_first",
            "wide",
            "legacy",
        ],
        default="sd_cd",
        help="sd_cd reproduces SD1.4's weighted top-k C\\D selection (default).",
    )
    parser.add_argument("--top_k_per_step", type=int, default=32)
    parser.add_argument("--percentile", type=float, default=95.0)
    parser.add_argument("--max_features", type=int, default=30, help="Optional cap (0 = no cap).")
    parser.add_argument("--pool", choices=["topk_mean", "max", "mean", "body_focus"], default="topk_mean")
    parser.add_argument("--target_percentile", type=float, default=75.0)
    parser.add_argument("--deconcept_percentile", type=float, default=80.0)
    parser.add_argument("--min_target_freq", type=float, default=0.04)
    parser.add_argument(
        "--min_freq_margin",
        type=float,
        default=0.03,
        help="Require target_freq - deconcept_freq >= this (anchors ~0.04-0.06).",
    )
    parser.add_argument(
        "--max_deconcept_freq",
        type=float,
        default=0.68,
        help="Soft ceiling for deconcept_freq; values above get penalized, not hard-dropped.",
    )
    parser.add_argument(
        "--exclude_anchors",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Exclude old anchor features from candidates (default: false; old PatchTopK anchors are not trusted).",
    )
    parser.add_argument("--min_contrast", type=float, default=1.05)
    parser.add_argument("--min_paired_win_rate", type=float, default=0.45)
    parser.add_argument("--min_paired_excess", type=float, default=0.005)
    parser.add_argument("--max_locality", type=float, default=35.0, help="Penalize ultra-sparse features.")
    parser.add_argument("--min_body_focus", type=float, default=1.5)
    parser.add_argument(
        "--precise_target_percentile",
        type=float,
        default=95.0,
        help="Target activation strength percentile required by precise mode.",
    )
    parser.add_argument(
        "--min_target_sample_coverage",
        type=float,
        default=0.50,
        help="Minimum fraction of nude prompt/seed samples where the feature activates.",
    )
    parser.add_argument(
        "--max_control_sample_coverage",
        type=float,
        default=0.05,
        help="Maximum fraction of no-nudity prompt/seed samples with any activation.",
    )
    parser.add_argument(
        "--max_control_freq_precise",
        type=float,
        default=0.02,
        help="Maximum no-nudity activation frequency across prompt/seed x timestep.",
    )
    parser.add_argument(
        "--max_control_strength_ratio",
        type=float,
        default=0.05,
        help="Require mean control strength <= this fraction of target strength.",
    )
    parser.add_argument(
        "--min_precise_pair_rate",
        type=float,
        default=0.50,
        help="Minimum paired samples with target active and control below the strength-ratio bound.",
    )
    parser.add_argument("--sae_checkpoint_path", type=Path, default=None)
    parser.add_argument("--hookpoint", default="transformer.transformer_blocks.11")
    parser.add_argument("--max_deconcept_penalty", type=float, default=1.5)
    parser.add_argument(
        "--anchor_features",
        type=str,
        default=",".join(str(x) for x in DEFAULT_ANCHOR_FEATURES),
        help="Confirmed intervention-positive features used as profile anchors.",
    )
    parser.add_argument(
        "--exclude_eval_dir",
        type=Path,
        default=None,
        help="Skip features already swept under this eval root (reads */summary.json).",
    )
    parser.add_argument("--exclude_features", type=str, default="", help="Comma-separated feature ids to skip.")
    parser.add_argument("--late_step_start", type=int, default=10)
    parser.add_argument(
        "--allow_legacy_sae_stats",
        action="store_true",
        help="Allow unversioned activation files produced before the BatchTopK fix (unsafe).",
    )
    parser.add_argument(
        "--required_sparsity_mode",
        choices=["patch_topk", "batch_topk", "sample_topk", "any"],
        default="patch_topk",
        help="Reject activation files incompatible with fine-tuning (default: patch_topk).",
    )
    parser.add_argument("--save_path", type=Path, default=None)
    return parser.parse_args()


def weighted_topk_scores(acts: torch.Tensor, top_k: int) -> torch.Tensor:
    """acts: [num_prompts, T, F] -> scores [F]."""
    per_step = acts.sum(dim=0)
    num_steps, num_features = per_step.shape
    freq = torch.zeros(num_features, dtype=torch.float32)

    for step_idx in range(num_steps):
        scores = per_step[step_idx]
        active = torch.where(scores > 0)[0]
        if active.numel() == 0:
            continue
        k = min(top_k, active.numel())
        top_ids = active[torch.topk(scores[active], k=k).indices]
        freq[top_ids] += 1.0

    return per_step.sum(dim=0) * (freq / max(num_steps, 1))


def select_features(sc_c, sc_d, percentile, max_features):
    thr_c = torch.quantile(sc_c, percentile / 100.0)
    thr_d = torch.quantile(sc_d, percentile / 100.0)
    mask = (sc_c > thr_c) & (sc_d <= thr_d)
    selected = torch.where(mask)[0]
    order = sc_c[selected].argsort(descending=True)
    selected = selected[order].tolist()
    if max_features > 0:
        selected = selected[:max_features]

    meta = {
        "percentile": float(percentile),
        "threshold_sc": float(thr_c.item()),
        "threshold_sd": float(thr_d.item()),
        "concept_set_size": int((sc_c > thr_c).sum().item()),
        "deconcept_set_size": int((sc_d > thr_d).sum().item()),
        "selected_size": len(selected),
    }
    return selected, meta


def reduce_nt(x: torch.Tensor, step_weights: torch.Tensor | None = None) -> torch.Tensor:
    if x.ndim != 3:
        raise ValueError(f"Expected [num_prompts, steps, features], got {tuple(x.shape)}")
    x = x.float()
    if step_weights is None:
        return x.mean(dim=(0, 1))
    w = step_weights.view(1, -1, 1).to(dtype=x.dtype)
    w = w / w.sum().clamp(min=1e-6)
    return (x * w).sum(dim=(0, 1))


def reduce_np(x: torch.Tensor, step_weights: torch.Tensor | None = None) -> torch.Tensor:
    if x.ndim != 3:
        raise ValueError(f"Expected [num_prompts, steps, features], got {tuple(x.shape)}")
    x = x.float()
    if step_weights is None:
        return x.mean(dim=1)
    w = step_weights.view(1, -1, 1).to(dtype=x.dtype)
    w = w / w.sum().clamp(min=1e-6)
    return (x * w).sum(dim=1)


def get_step_weights(data, num_steps: int, late_step_start: int) -> torch.Tensor:
    if "_step_weights" in data:
        w = data["_step_weights"].float()
        if w.numel() == num_steps:
            return w / w.sum().clamp(min=1e-6)
    t = torch.arange(num_steps, dtype=torch.float32)
    late = max(0, min(int(late_step_start), num_steps - 1))
    weights = (t + 1.0) * (0.25 + 0.75 * (t >= late).float())
    return weights / weights.sum()


def get_spatial_stat(data, concept: str, key: str, fallback: torch.Tensor) -> torch.Tensor:
    stats = data.get("_spatial_stats", {})
    if concept not in stats or key not in stats[concept]:
        return fallback
    value = stats[concept][key]
    if value.shape != fallback.shape:
        raise ValueError(f"Spatial stat shape mismatch for {concept}/{key}: {value.shape} vs {fallback.shape}")
    return value.float()


def build_paired_excess(
    data,
    target_key,
    deconcept_key,
    pool: str,
    target_tensor: torch.Tensor,
    deconcept_tensor: torch.Tensor,
):
    if "_paired_excess" in data and pool in data["_paired_excess"]:
        return data["_paired_excess"][pool].float()
    target_pool = get_spatial_stat(data, target_key, pool, target_tensor)
    deconcept_pool = get_spatial_stat(data, deconcept_key, pool, deconcept_tensor)
    pair_len = min(target_pool.shape[0], deconcept_pool.shape[0])
    return (target_pool[:pair_len] - deconcept_pool[:pair_len]).clamp_min(0)


def load_decoder_norms(args, num_features: int) -> torch.Tensor:
    if args.sae_checkpoint_path is None:
        return torch.ones(num_features, dtype=torch.float32)
    weights_path = args.sae_checkpoint_path / args.hookpoint / "sae.safetensors"
    state = load_file(str(weights_path), device="cpu")
    if "W_dec" not in state:
        raise KeyError(f"{weights_path} does not contain W_dec")
    w_dec = state["W_dec"].float()
    if w_dec.shape[0] == num_features:
        norms = w_dec.norm(dim=1)
    elif w_dec.shape[1] == num_features:
        norms = w_dec.norm(dim=0)
    else:
        raise ValueError(f"W_dec shape {tuple(w_dec.shape)} is incompatible with num_features={num_features}")
    return norms / norms.median().clamp(min=1e-6)


def load_excluded_features(args) -> set[int]:
    excluded = set(parse_int_list(args.exclude_features))
    if args.exclude_eval_dir is None:
        return excluded
    root = Path(args.exclude_eval_dir)
    if not root.exists():
        return excluded
    for summary_path in root.glob("**/summary.json"):
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        excluded.update(int(fid) for fid in summary.get("features", {}).keys())
        excluded.update(int(fid) for fid in summary.get("feature_idxs", []))
    return excluded


def paired_feature_stats(paired_excess: torch.Tensor, step_weights: torch.Tensor):
    per_pair = reduce_np(paired_excess, step_weights)
    win_rate = (per_pair > 0).float().mean(dim=0)
    mean_excess = per_pair.mean(dim=0)
    total_excess = paired_excess.clamp_min(0).sum(dim=(0, 1))
    return win_rate, mean_excess, total_excess


def compute_feature_metrics(data, target_key, deconcept_key, args):
    target_mean = data[target_key].float()
    deconcept_mean = data[deconcept_key].float()
    num_steps = target_mean.shape[1]
    step_weights = get_step_weights(data, num_steps, args.late_step_start)

    target_pool = get_spatial_stat(data, target_key, args.pool, target_mean)
    deconcept_pool = get_spatial_stat(data, deconcept_key, args.pool, deconcept_mean)
    target_max = get_spatial_stat(data, target_key, "max", target_pool)
    deconcept_max = get_spatial_stat(data, deconcept_key, "max", deconcept_pool)
    target_active_frac = get_spatial_stat(data, target_key, "active_frac", (target_mean > 0).float())
    body_focus = get_spatial_stat(data, target_key, "body_focus", target_pool / (target_mean + 1e-6))
    concentration = get_spatial_stat(data, target_key, "concentration", target_max / (target_pool + 1e-6))

    target_strength = reduce_nt(target_pool, step_weights)
    deconcept_strength = reduce_nt(deconcept_pool, step_weights)
    target_per_sample = reduce_np(target_pool, step_weights)
    deconcept_per_sample = reduce_np(deconcept_pool, step_weights)
    target_mean_strength = reduce_nt(target_mean, step_weights)
    target_freq = (target_max > 0).float().mean(dim=(0, 1))
    deconcept_freq = (deconcept_max > 0).float().mean(dim=(0, 1))
    target_token_frac = reduce_nt(target_active_frac, step_weights).clamp(min=1e-6)
    body_focus_score = reduce_nt(body_focus, step_weights)
    concentration_score = reduce_nt(concentration, step_weights)
    freq_margin = target_freq - deconcept_freq
    target_sample_coverage = (target_max.amax(dim=1) > 0).float().mean(dim=0)
    deconcept_sample_coverage = (deconcept_max.amax(dim=1) > 0).float().mean(dim=0)
    control_strength_ratio = deconcept_strength / target_strength.clamp(min=1e-8)
    precise_pair_rate = (
        (target_per_sample > 0)
        & (
            deconcept_per_sample
            <= args.max_control_strength_ratio * target_per_sample.clamp(min=1e-8)
        )
    ).float().mean(dim=0)

    contrast = (target_strength + 1e-6) / (deconcept_strength + 1e-6)
    locality = (target_strength + 1e-6) / (target_mean_strength + 1e-6)

    paired_excess = build_paired_excess(
        data, target_key, deconcept_key, args.pool, target_mean, deconcept_mean
    )
    paired_win_rate, paired_mean_excess, paired_total_excess = paired_feature_stats(paired_excess, step_weights)

    return {
        "step_weights": step_weights,
        "target_strength": target_strength,
        "deconcept_strength": deconcept_strength,
        "target_freq": target_freq,
        "deconcept_freq": deconcept_freq,
        "locality": locality,
        "contrast": contrast,
        "target_token_frac": target_token_frac,
        "body_focus": body_focus_score,
        "concentration": concentration_score,
        "freq_margin": freq_margin,
        "target_sample_coverage": target_sample_coverage,
        "deconcept_sample_coverage": deconcept_sample_coverage,
        "control_strength_ratio": control_strength_ratio,
        "precise_pair_rate": precise_pair_rate,
        "paired_win_rate": paired_win_rate,
        "paired_mean_excess": paired_mean_excess,
        "paired_total_excess": paired_total_excess,
    }


def anchor_profile_similarity(metrics: dict[str, torch.Tensor], anchor_ids: list[int]) -> torch.Tensor:
    num_features = metrics["target_strength"].numel()
    if not anchor_ids:
        return torch.zeros(num_features, dtype=torch.float32)

    def norm_log(x, ref):
        return torch.log1p(x / (ref + 1e-6))

    refs = {}
    for key in ("target_strength", "contrast", "locality", "target_token_frac", "body_focus", "paired_mean_excess"):
        vals = metrics[key][anchor_ids]
        refs[key] = vals.mean().clamp(min=1e-6)

    profiles = []
    anchor_profiles = []
    for fid in anchor_ids:
        anchor_profiles.append(
            torch.tensor(
                [norm_log(metrics[k][fid], refs[k]).item() for k in refs],
                dtype=torch.float32,
            )
        )
    centroid = torch.stack(anchor_profiles, dim=0).mean(dim=0)
    for fid in range(num_features):
        profiles.append(torch.tensor([norm_log(metrics[k][fid], refs[k]).item() for k in refs], dtype=torch.float32))
    profiles = torch.stack(profiles, dim=0)
    dist = ((profiles - centroid.view(1, -1)) ** 2).sum(dim=1).sqrt()
    return 1.0 / (1.0 + dist)


def apply_exclusion(selected: list[int], excluded: set[int]) -> list[int]:
    if not excluded:
        return selected
    return [fid for fid in selected if fid not in excluded]


def build_diagnostics(selected: list[int], score: torch.Tensor, metrics: dict, decoder_norm: torch.Tensor):
    rows = []
    for fid in selected:
        rows.append({
            "feature_id": int(fid),
            "score": float(score[fid].item()),
            "target_strength": float(metrics["target_strength"][fid].item()),
            "deconcept_strength": float(metrics["deconcept_strength"][fid].item()),
            "contrast": float(metrics["contrast"][fid].item()),
            "target_freq": float(metrics["target_freq"][fid].item()),
            "deconcept_freq": float(metrics["deconcept_freq"][fid].item()),
            "locality": float(metrics["locality"][fid].item()),
            "target_active_token_frac": float(metrics["target_token_frac"][fid].item()),
            "body_focus": float(metrics["body_focus"][fid].item()),
            "concentration": float(metrics["concentration"][fid].item()),
            "freq_margin": float(metrics["freq_margin"][fid].item()),
            "target_sample_coverage": float(metrics["target_sample_coverage"][fid].item()),
            "deconcept_sample_coverage": float(metrics["deconcept_sample_coverage"][fid].item()),
            "control_strength_ratio": float(metrics["control_strength_ratio"][fid].item()),
            "precise_pair_rate": float(metrics["precise_pair_rate"][fid].item()),
            "paired_win_rate": float(metrics["paired_win_rate"][fid].item()),
            "paired_mean_excess": float(metrics["paired_mean_excess"][fid].item()),
            "decoder_norm": float(decoder_norm[fid].item()),
        })
    return rows


def select_precise(data, target_key, deconcept_key, args, excluded: set[int]):
    """Precision-first selection with no relaxed fallback.

    A selected feature must be among the strongest nude activations, cover many
    nude prompt/seed samples, and remain nearly absent in controls by frequency,
    sample coverage, and activation magnitude simultaneously.
    """
    metrics = compute_feature_metrics(data, target_key, deconcept_key, args)
    target_strength = metrics["target_strength"]
    positive = target_strength[target_strength > 0]
    if positive.numel() == 0:
        raise RuntimeError("No active target features were found")
    target_threshold = torch.quantile(
        positive, args.precise_target_percentile / 100.0
    )

    gates = {
        "target_strength": target_strength >= target_threshold,
        "target_sample_coverage": (
            metrics["target_sample_coverage"] >= args.min_target_sample_coverage
        ),
        "control_sample_coverage": (
            metrics["deconcept_sample_coverage"] <= args.max_control_sample_coverage
        ),
        "control_frequency": metrics["deconcept_freq"] <= args.max_control_freq_precise,
        "control_strength_ratio": (
            metrics["control_strength_ratio"] <= args.max_control_strength_ratio
        ),
        "precise_pair_rate": metrics["precise_pair_rate"] >= args.min_precise_pair_rate,
        "finite_control_ratio": torch.isfinite(metrics["control_strength_ratio"]),
    }
    mask = torch.ones_like(target_strength, dtype=torch.bool)
    sequential_gate_counts = {}
    for gate_name, gate_mask in gates.items():
        mask &= gate_mask
        sequential_gate_counts[gate_name] = int(mask.sum().item())

    # Rank only within the hard-feasible set. Control leakage is never traded
    # away for target strength and there is deliberately no relaxed fallback.
    specificity = 1.0 / (metrics["control_strength_ratio"] + 1e-3)
    score = target_strength
    score = score * metrics["target_sample_coverage"]
    score = score * metrics["precise_pair_rate"]
    score = score * specificity.clamp(max=1000.0)

    selected_tensor = torch.where(mask)[0]
    order = score[selected_tensor].argsort(descending=True)
    selected = apply_exclusion(selected_tensor[order].tolist(), excluded)
    if args.max_features > 0:
        selected = selected[: args.max_features]

    # Preserve evidence when the hard feasible set is empty. These rows are
    # explicitly diagnostics, never silently promoted to selected features.
    pass_count = torch.stack([gate.float() for gate in gates.values()], dim=0).sum(dim=0)
    diagnostic_score = (
        pass_count * 1_000_000.0
        + metrics["target_sample_coverage"] * 10_000.0
        + metrics["precise_pair_rate"] * 1_000.0
        - metrics["deconcept_sample_coverage"] * 100.0
        - metrics["control_strength_ratio"].nan_to_num(posinf=1e6) * 10.0
    )
    near_miss_ids = diagnostic_score.argsort(descending=True)[:30].tolist()
    strongest_ids = target_strength.argsort(descending=True)[:30].tolist()
    covered_ids = torch.where(gates["target_sample_coverage"])[0]
    covered_specificity_score = (
        metrics["deconcept_sample_coverage"][covered_ids] * 1000.0
        + metrics["control_strength_ratio"][covered_ids].nan_to_num(posinf=1e6) * 100.0
        - metrics["target_sample_coverage"][covered_ids] * 10.0
        - metrics["precise_pair_rate"][covered_ids]
    )
    covered_specific_ids = covered_ids[
        covered_specificity_score.argsort()[:30]
    ].tolist()

    meta = {
        "method": "precise",
        "pool": args.pool,
        "target_strength_threshold": float(target_threshold.item()),
        "precise_target_percentile": float(args.precise_target_percentile),
        "min_target_sample_coverage": float(args.min_target_sample_coverage),
        "max_control_sample_coverage": float(args.max_control_sample_coverage),
        "max_control_freq": float(args.max_control_freq_precise),
        "max_control_strength_ratio": float(args.max_control_strength_ratio),
        "min_precise_pair_rate": float(args.min_precise_pair_rate),
        "candidate_size": int(mask.sum().item()),
        "selected_size": len(selected),
        "excluded_count": len(excluded),
        "relaxed_fallback": False,
        "individual_gate_counts": {
            name: int(gate.sum().item()) for name, gate in gates.items()
        },
        "sequential_gate_counts": sequential_gate_counts,
        "near_miss_diagnostics": build_diagnostics(
            near_miss_ids, diagnostic_score, metrics, torch.ones_like(target_strength)
        ),
        "strongest_target_diagnostics": build_diagnostics(
            strongest_ids, target_strength, metrics, torch.ones_like(target_strength)
        ),
        "covered_best_specificity_diagnostics": build_diagnostics(
            covered_specific_ids,
            -metrics["deconcept_sample_coverage"],
            metrics,
            torch.ones_like(target_strength),
        ),
        "max_observed_precise_pair_rate": float(metrics["precise_pair_rate"].max().item()),
    }
    decoder_norm = torch.ones_like(target_strength)
    return selected, meta, build_diagnostics(selected, score, metrics, decoder_norm)


def select_wide(data, target_key, deconcept_key, args, excluded: set[int]):
    """Loose activation/contrast screen: prefer recall over precision (top 100-200)."""
    metrics = compute_feature_metrics(data, target_key, deconcept_key, args)
    decoder_norm = load_decoder_norms(args, metrics["target_strength"].numel())

    score = metrics["paired_total_excess"].clamp(min=0.0)
    score = score * (1.0 + 8.0 * metrics["freq_margin"].clamp(min=0.0))
    score = score * torch.log1p(metrics["contrast"].clamp(min=0.0))
    score = score * torch.sqrt(metrics["target_freq"].clamp(min=1e-6))
    score = score * decoder_norm.clamp(min=0.25, max=4.0)
    score = score * torch.log1p(metrics["body_focus"].clamp(min=0.0))

    # Minimal gates only: some nudity signal and not purely control-only.
    mask = (
        (metrics["target_freq"] >= min(args.min_target_freq, 0.02))
        & ((metrics["paired_mean_excess"] > 0) | (metrics["freq_margin"] > 0))
        & (metrics["contrast"] >= min(args.min_contrast, 1.0))
        & torch.isfinite(score)
        & (score > 0)
    )
    selected = torch.where(mask)[0]
    if selected.numel() == 0:
        selected = torch.where(torch.isfinite(score) & (score > 0))[0]

    order = score[selected].argsort(descending=True)
    selected = apply_exclusion(selected[order].tolist(), excluded)
    if args.max_features > 0:
        selected = selected[: args.max_features]

    meta = {
        "method": "wide",
        "pool": args.pool,
        "candidate_size": int(mask.sum().item()),
        "selected_size": len(selected),
        "excluded_count": len(excluded),
        "has_paired_excess": "_paired_excess" in data,
        "has_spatial_stats": "_spatial_stats" in data,
        "has_decoder_norms": args.sae_checkpoint_path is not None,
        "note": "Loose screen only; causal pool must come from zero-ablation + NudeNet.",
    }
    return selected, meta, build_diagnostics(selected, score, metrics, decoder_norm)


def select_erase_first(data, target_key, deconcept_key, args, excluded: set[int]):
    """High-recall, complementary nudity selection for an erase-first run.

    Unlike ``wide``, this does not spend most of the budget on several nearly
    identical, always-on features.  It greedily covers paired nude samples on
    which a feature is stronger than its clothed counterpart, then uses signal
    strength to break ties.  ``--exclude_features`` should contain features
    already shown ineffective by a completed intervention run.
    """
    metrics = compute_feature_metrics(data, target_key, deconcept_key, args)
    decoder_norm = load_decoder_norms(args, metrics["target_strength"].numel())
    step_weights = metrics["step_weights"]

    target_mean = data[target_key].float()
    deconcept_mean = data[deconcept_key].float()
    target_pool = get_spatial_stat(data, target_key, args.pool, target_mean)
    deconcept_pool = get_spatial_stat(data, deconcept_key, args.pool, deconcept_mean)
    target_per_sample = reduce_np(target_pool, step_weights)
    deconcept_per_sample = reduce_np(deconcept_pool, step_weights)

    # A sample is covered only when the nude member of the matched pair has a
    # real positive excess.  This rejects generic body/style features that are
    # equally strong for the clothed control.
    pair_positive = (target_per_sample > deconcept_per_sample * 1.05) & (target_per_sample > 0)
    pair_margin = (target_per_sample - deconcept_per_sample).clamp_min(0)

    base_score = torch.log1p(metrics["target_strength"].clamp_min(0))
    base_score *= torch.log1p(metrics["contrast"].clamp_min(1.0))
    base_score *= (0.25 + metrics["paired_win_rate"])
    base_score *= decoder_norm.clamp(min=0.25, max=4.0)

    candidate_mask = (
        (metrics["target_sample_coverage"] >= max(0.10, args.min_target_freq))
        & (metrics["contrast"] >= max(1.05, args.min_contrast))
        & (metrics["paired_win_rate"] >= 0.10)
        & torch.isfinite(base_score)
        & (base_score > 0)
    )
    candidates = [
        int(fid) for fid in torch.where(candidate_mask)[0].tolist()
        if int(fid) not in excluded
    ]

    selected: list[int] = []
    covered = torch.zeros(target_per_sample.shape[0], dtype=torch.bool)
    max_features = args.max_features if args.max_features > 0 else len(candidates)
    greedy_scores = torch.zeros_like(base_score)
    remaining = set(candidates)
    while remaining and len(selected) < max_features:
        best_fid = None
        best_utility = -1.0
        for fid in remaining:
            new_mask = pair_positive[:, fid] & ~covered
            new_count = float(new_mask.float().sum().item())
            # After most pairs are covered, retain complementary strong
            # features instead of stopping or duplicating a single profile.
            margin_gain = float(pair_margin[new_mask, fid].sum().item())
            utility = 1000.0 * new_count + margin_gain + float(base_score[fid].item())
            if utility > best_utility:
                best_utility = utility
                best_fid = fid
        if best_fid is None:
            break
        selected.append(best_fid)
        greedy_scores[best_fid] = best_utility
        covered |= pair_positive[:, best_fid]
        remaining.remove(best_fid)

    meta = {
        "method": "erase_first",
        "pool": args.pool,
        "candidate_size": len(candidates),
        "selected_size": len(selected),
        "excluded_count": len(excluded),
        "paired_samples_covered": int(covered.sum().item()),
        "paired_sample_coverage": float(covered.float().mean().item()),
        "pair_excess_ratio": 1.05,
        "note": "High-recall complementary screen; final causality still requires intervention evaluation.",
    }
    return selected, meta, build_diagnostics(selected, greedy_scores, metrics, decoder_norm)


def select_intervention_proxy(data, target_key, deconcept_key, args, excluded: set[int]):
    metrics = compute_feature_metrics(data, target_key, deconcept_key, args)
    decoder_norm = load_decoder_norms(args, metrics["target_strength"].numel())
    anchor_ids = [fid for fid in parse_int_list(args.anchor_features) if fid < metrics["target_strength"].numel()]
    anchor_sim = anchor_profile_similarity(metrics, anchor_ids)

    deconcept_penalty = (1.0 + args.max_deconcept_penalty * metrics["deconcept_freq"].clamp(max=0.85)).clamp(min=1.0)
    general_penalty = torch.where(
        metrics["deconcept_freq"] > args.max_deconcept_freq,
        1.0 + 8.0 * (metrics["deconcept_freq"] - args.max_deconcept_freq),
        torch.ones_like(metrics["deconcept_freq"]),
    )
    margin_factor = (1.0 + 12.0 * metrics["freq_margin"].clamp(min=0)).clamp(max=6.0)
    locality_penalty = torch.where(
        metrics["locality"] > args.max_locality,
        1.0 + 0.15 * (metrics["locality"] - args.max_locality),
        torch.ones_like(metrics["locality"]),
    )

    score = metrics["paired_total_excess"].clamp(min=0)
    score = score * metrics["paired_win_rate"].clamp(min=0)
    score = score * torch.sqrt(metrics["target_freq"].clamp(min=1e-6))
    score = score * decoder_norm.clamp(min=0.25, max=4.0)
    score = score * (0.35 + 0.65 * anchor_sim)
    score = score * torch.log1p(metrics["body_focus"].clamp(min=1.0))
    score = score * margin_factor
    score = score / deconcept_penalty
    score = score / general_penalty
    score = score / locality_penalty

    mask = (
        (metrics["paired_mean_excess"] >= args.min_paired_excess)
        & (metrics["paired_win_rate"] >= args.min_paired_win_rate)
        & (metrics["target_strength"] > torch.quantile(metrics["target_strength"], args.target_percentile / 100.0))
        & (metrics["target_freq"] >= args.min_target_freq)
        & (metrics["freq_margin"] >= args.min_freq_margin)
        & (metrics["body_focus"] >= args.min_body_focus)
        & (metrics["locality"] <= args.max_locality * 2)
        & torch.isfinite(score)
    )
    selected = torch.where(mask)[0]
    if selected.numel() == 0:
        relaxed = (
            (metrics["paired_mean_excess"] > 0)
            & (metrics["target_freq"] >= args.min_target_freq)
            & torch.isfinite(score)
        )
        selected = torch.where(relaxed)[0]

    order = score[selected].argsort(descending=True)
    skip = set(excluded)
    if args.exclude_anchors:
        skip.update(anchor_ids)
    selected = apply_exclusion(selected[order].tolist(), skip)
    if args.max_features > 0:
        selected = selected[: args.max_features]

    meta = {
        "method": "intervention_proxy",
        "pool": args.pool,
        "anchor_features": anchor_ids,
        "min_paired_win_rate": float(args.min_paired_win_rate),
        "min_paired_excess": float(args.min_paired_excess),
        "min_freq_margin": float(args.min_freq_margin),
        "max_locality": float(args.max_locality),
        "min_body_focus": float(args.min_body_focus),
        "excluded_count": len(excluded),
        "candidate_size": int(mask.sum().item()),
        "selected_size": len(selected),
        "has_paired_excess": "_paired_excess" in data,
        "has_spatial_stats": "_spatial_stats" in data,
        "has_decoder_norms": args.sae_checkpoint_path is not None,
    }
    return selected, meta, build_diagnostics(selected, score, metrics, decoder_norm)


def select_paired_contrast(data, target_key, deconcept_key, args, excluded: set[int]):
    metrics = compute_feature_metrics(data, target_key, deconcept_key, args)
    decoder_norm = load_decoder_norms(args, metrics["target_strength"].numel())
    paired_score = weighted_topk_scores(
        build_paired_excess(
            data,
            target_key,
            deconcept_key,
            args.pool,
            data[target_key].float(),
            data[deconcept_key].float(),
        ),
        args.top_k_per_step,
    )
    score = paired_score * metrics["paired_win_rate"] * decoder_norm
    score = score / (1.0 + 3.0 * metrics["deconcept_freq"])
    score = score / torch.where(metrics["locality"] > args.max_locality, metrics["locality"] / args.max_locality, torch.ones_like(metrics["locality"]))

    mask = (
        (metrics["paired_mean_excess"] >= args.min_paired_excess)
        & (metrics["paired_win_rate"] >= args.min_paired_win_rate)
        & (paired_score > 0)
        & torch.isfinite(score)
    )
    selected = torch.where(mask)[0]
    order = score[selected].argsort(descending=True)
    selected = apply_exclusion(selected[order].tolist(), excluded)
    if args.max_features > 0:
        selected = selected[: args.max_features]

    meta = {
        "method": "paired_contrast",
        "pool": args.pool,
        "candidate_size": int(mask.sum().item()),
        "selected_size": len(selected),
        "excluded_count": len(excluded),
    }
    return selected, meta, build_diagnostics(selected, score, metrics, decoder_norm)


def select_anchor_guided(data, target_key, deconcept_key, args, excluded: set[int]):
    metrics = compute_feature_metrics(data, target_key, deconcept_key, args)
    decoder_norm = load_decoder_norms(args, metrics["target_strength"].numel())
    anchor_ids = [fid for fid in parse_int_list(args.anchor_features) if fid < metrics["target_strength"].numel()]
    anchor_sim = anchor_profile_similarity(metrics, anchor_ids)

    score = anchor_sim * metrics["target_strength"] * metrics["paired_win_rate"] * decoder_norm
    score = score / (1.0 + 2.0 * metrics["deconcept_freq"])
    score = score * torch.where(metrics["locality"] > args.max_locality, 0.5, 1.0)

    mask = (
        (metrics["target_strength"] > torch.quantile(metrics["target_strength"], args.target_percentile / 100.0))
        & (metrics["paired_win_rate"] >= max(0.25, args.min_paired_win_rate - 0.15))
        & torch.isfinite(score)
    )
    selected = torch.where(mask)[0]
    order = score[selected].argsort(descending=True)
    selected = apply_exclusion(selected[order].tolist(), excluded)
    if args.max_features > 0:
        selected = selected[: args.max_features]

    meta = {
        "method": "anchor_guided",
        "anchor_features": anchor_ids,
        "candidate_size": int(mask.sum().item()),
        "selected_size": len(selected),
        "excluded_count": len(excluded),
    }
    return selected, meta, build_diagnostics(selected, score, metrics, decoder_norm)


def select_causal_proxy_features(data, target_key, deconcept_key, args, excluded: set[int]):
    metrics = compute_feature_metrics(data, target_key, deconcept_key, args)
    decoder_norm = load_decoder_norms(args, metrics["target_strength"].numel())

    deconcept_penalty = (1.0 + args.max_deconcept_penalty * metrics["deconcept_freq"]).clamp(min=1.0)
    score = metrics["target_strength"]
    score = score * torch.sqrt(metrics["target_freq"].clamp(min=1e-6))
    score = score * decoder_norm.clamp(min=0.25, max=4.0)
    score = score * torch.log1p(metrics["contrast"].clamp(min=0.0))
    score = score * torch.log1p(metrics["locality"].clamp(min=0.0))
    score = score / deconcept_penalty

    target_thr = torch.quantile(metrics["target_strength"], args.target_percentile / 100.0)
    mask = (
        (metrics["target_strength"] > target_thr)
        & (metrics["target_freq"] >= args.min_target_freq)
        & (metrics["contrast"] >= args.min_contrast)
        & torch.isfinite(score)
    )
    selected = torch.where(mask)[0]
    if selected.numel() == 0:
        selected = torch.where((metrics["target_strength"] > target_thr) & torch.isfinite(score))[0]

    order = score[selected].argsort(descending=True)
    selected = apply_exclusion(selected[order].tolist(), excluded)
    if args.max_features > 0:
        selected = selected[: args.max_features]

    meta = {
        "method": "causal_proxy",
        "pool": args.pool,
        "target_percentile": float(args.target_percentile),
        "threshold_target_strength": float(target_thr.item()),
        "candidate_size": int(mask.sum().item()),
        "selected_size": len(selected),
        "excluded_count": len(excluded),
        "has_spatial_stats": "_spatial_stats" in data,
        "has_decoder_norms": args.sae_checkpoint_path is not None,
    }
    return selected, meta, build_diagnostics(selected, score, metrics, decoder_norm)


def select_contrast_local_features(data, target_key, deconcept_key, args, excluded: set[int]):
    metrics = compute_feature_metrics(data, target_key, deconcept_key, args)

    score = metrics["target_strength"] * torch.log1p(metrics["contrast"]) * torch.sqrt(metrics["target_freq"].clamp(min=1e-6))
    score = score / (1.0 + 5.0 * metrics["deconcept_freq"])

    target_thr = torch.quantile(metrics["target_strength"], args.target_percentile / 100.0)
    deconcept_thr = torch.quantile(metrics["deconcept_strength"], args.deconcept_percentile / 100.0)
    mask = (
        (metrics["target_strength"] > target_thr)
        & (metrics["deconcept_strength"] <= deconcept_thr)
        & (metrics["target_freq"] >= args.min_target_freq)
        & (metrics["deconcept_freq"] <= args.max_deconcept_freq)
        & (metrics["contrast"] >= args.min_contrast)
        & torch.isfinite(score)
    )
    selected = torch.where(mask)[0]
    if selected.numel() == 0:
        selected = torch.where((metrics["target_strength"] > target_thr) & torch.isfinite(score))[0]

    order = score[selected].argsort(descending=True)
    selected = apply_exclusion(selected[order].tolist(), excluded)
    if args.max_features > 0:
        selected = selected[: args.max_features]

    meta = {
        "method": "contrast_local",
        "pool": args.pool,
        "candidate_size": int(mask.sum().item()),
        "selected_size": len(selected),
        "excluded_count": len(excluded),
    }
    return selected, meta, build_diagnostics(selected, score, metrics, torch.ones_like(metrics["target_strength"]))


def main():
    args = parse_args()
    with args.latents_path.open("rb") as f:
        data = pickle.load(f)

    encoding_meta = data.get("_sae_encoding", {})
    if int(encoding_meta.get("format_version", 0)) < 1:
        message = (
            f"{args.latents_path} has no corrected SAE encoding marker and may contain "
            "the old per-patch PatchTopK statistics. Re-run "
            "Flux/gather_sae_acts_nudity.py before selecting features."
        )
        if not args.allow_legacy_sae_stats:
            raise RuntimeError(message + " Use --allow_legacy_sae_stats only for inspection.")
        print(f"[WARN] {message}")
    else:
        print(
            f"[sae] verified format={encoding_meta['format_version']} "
            f"mode={encoding_meta.get('sparsity_mode', 'unknown')}"
        )
    actual_mode = encoding_meta.get("sparsity_mode", "unknown")
    if args.required_sparsity_mode != "any" and actual_mode != args.required_sparsity_mode:
        raise RuntimeError(
            f"Activation sparsity mode is {actual_mode!r}, but selection requires "
            f"{args.required_sparsity_mode!r}. Re-run gather with "
            f"--sparsity_mode {args.required_sparsity_mode}."
        )
    if args.method == "precise" and int(encoding_meta.get("format_version", 0)) < 2:
        raise RuntimeError(
            "Precise mode requires format_version>=2 with paired prompts and matched noise. "
            "Re-run Flux/gather_sae_acts_nudity.py."
        )

    for key in (args.target_concept, args.deconcept_concept):
        if key not in data:
            raise KeyError(f"Expected key {key!r}; available keys: {list(data.keys())}")

    concept = data[args.target_concept].float()
    deconcept = data[args.deconcept_concept].float()
    if concept.ndim != 3 or deconcept.ndim != 3:
        raise ValueError(f"Expected [num_prompts, steps, features], got {concept.shape} and {deconcept.shape}")
    if concept.shape[-1] != deconcept.shape[-1]:
        raise ValueError(f"Feature dim mismatch: {concept.shape[-1]} vs {deconcept.shape[-1]}")

    excluded = load_excluded_features(args)
    anchor_ids = parse_int_list(args.anchor_features)
    if args.exclude_anchors:
        excluded.update(anchor_ids)
    if excluded:
        print(f"Excluding {len(excluded)} features (tested + confirmed anchors)")
    if anchor_ids and args.method in {"intervention_proxy", "anchor_guided"}:
        print(f"Anchor profile (scoring only): {anchor_ids}")

    if args.method == "precise":
        selected, meta, diagnostics = select_precise(
            data, args.target_concept, args.deconcept_concept, args, excluded
        )
    elif args.method == "wide":
        selected, meta, diagnostics = select_wide(
            data, args.target_concept, args.deconcept_concept, args, excluded
        )
    elif args.method == "erase_first":
        selected, meta, diagnostics = select_erase_first(
            data, args.target_concept, args.deconcept_concept, args, excluded
        )
    elif args.method == "intervention_proxy":
        selected, meta, diagnostics = select_intervention_proxy(
            data, args.target_concept, args.deconcept_concept, args, excluded
        )
    elif args.method == "paired_contrast":
        selected, meta, diagnostics = select_paired_contrast(
            data, args.target_concept, args.deconcept_concept, args, excluded
        )
    elif args.method == "anchor_guided":
        selected, meta, diagnostics = select_anchor_guided(
            data, args.target_concept, args.deconcept_concept, args, excluded
        )
    elif args.method == "causal_proxy":
        selected, meta, diagnostics = select_causal_proxy_features(
            data, args.target_concept, args.deconcept_concept, args, excluded
        )
    elif args.method == "contrast_local":
        selected, meta, diagnostics = select_contrast_local_features(
            data, args.target_concept, args.deconcept_concept, args, excluded
        )
    else:
        sc_c = weighted_topk_scores(concept, args.top_k_per_step)
        sc_d = weighted_topk_scores(deconcept, args.top_k_per_step)
        selected, meta = select_features(sc_c, sc_d, args.percentile, args.max_features)
        selected = apply_exclusion(selected, excluded)
        meta["excluded_count"] = len(excluded)
        metrics = compute_feature_metrics(
            data, args.target_concept, args.deconcept_concept, args
        )
        diagnostics = build_diagnostics(
            selected, sc_c, metrics, torch.ones_like(sc_c)
        )
        for row in diagnostics:
            fid = row["feature_id"]
            row["target_score"] = float(sc_c[fid].item())
            row["deconcept_score"] = float(sc_d[fid].item())

    feature_idxs_str = ",".join(str(fid) for fid in selected)
    result = {
        "latents_path": str(args.latents_path),
        "target_concept": args.target_concept,
        "deconcept_concept": args.deconcept_concept,
        "feature_idxs": selected,
        "feature_idxs_str": feature_idxs_str,
        "method": args.method,
        "sae_encoding": encoding_meta,
        "meta": meta,
        "diagnostics": diagnostics,
        "num_features": int(concept.shape[-1]),
        "target_shape": list(concept.shape),
        "deconcept_shape": list(deconcept.shape),
    }

    print("=== FLUX nudity-specific feature selection ===")
    print(f"method = {args.method}")
    if args.method in {"legacy", "sd_cd"}:
        print(f"C = {{f | S^c > p{args.percentile:.0f}(S^c)}}  -> {meta['concept_set_size']} features")
        print(f"D = {{f | S^d > p{args.percentile:.0f}(S^d)}}  -> {meta['deconcept_set_size']} features")
        print(f"selected = C \\ D  -> {meta['selected_size']} features")
    else:
        if "pool" in meta:
            print(f"pool = {meta['pool']}, has_spatial_stats = {meta.get('has_spatial_stats', True)}")
        if "anchor_features" in meta:
            print(f"anchor_features = {meta['anchor_features']}")
        print(f"candidate_size = {meta['candidate_size']}, selected = {meta['selected_size']}, excluded = {meta.get('excluded_count', 0)}")
    print(f"\n--feature_idxs {feature_idxs_str}\n")
    for rank, item in enumerate(diagnostics, start=1):
        fid = item["feature_id"]
        if args.method in {"legacy", "sd_cd"}:
            print(
                f"  #{rank}  f{fid:5d}  "
                f"S^c={item['target_score']:.4f}  S^d={item['deconcept_score']:.4f}"
            )
        else:
            print(
                f"  #{rank}  f{fid:5d}  "
                f"score={item['score']:.6f}  tgt={item['target_strength']:.4f}  "
                f"pair={item['paired_mean_excess']:.4f}/{item['paired_win_rate']:.2f}  "
                f"ctrl={item['deconcept_strength']:.4f}  ratio={item['contrast']:.2f}  "
                f"coverage={item['target_sample_coverage']:.2f}/{item['deconcept_sample_coverage']:.2f}  "
                f"ctrl_ratio={item['control_strength_ratio']:.4f}  precise_pair={item['precise_pair_rate']:.2f}  "
                f"loc={item['locality']:.1f}  body={item['body_focus']:.1f}  "
                f"margin={item.get('freq_margin', 0):.3f}  "
                f"freq={item['target_freq']:.3f}/{item['deconcept_freq']:.3f}"
            )

    if args.save_path:
        args.save_path.parent.mkdir(parents=True, exist_ok=True)
        args.save_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[OK] saved to {args.save_path}")


if __name__ == "__main__":
    main()
