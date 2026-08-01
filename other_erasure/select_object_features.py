"""
Select concept-specific SAE features for one or more object classes.

Template-aligned activation difference (diff_top):
    For each imagenet template index i, subtract other-class activations from target:
        diff[i, t, f] = act_target[i, t, f] - agg(act_other[i, t, f])
    Keep only positive excess (ReLU), then score with weighted top-k frequency:
        S_f = weighted_topk_scores(ReLU(diff))
    Select top-N features that consistently win on templates:
        win_rate(f) = fraction of templates where mean_t diff[i, t, f] > 0
    This cancels shared template/style signal that is similar across all cartoon names.

Multi-concept mode selects a balanced per-concept set.  Each target is compared
only with non-target objects, so the other concepts being erased are not treated
as negatives.  The union is saved at the JSON top level for fine_tune_object.py.

Supports both gather_sae_acts_object.py formats:
    legacy: {class_name: [80, T, F]}
    v2: {"stats": {"mean"/"max"/"top_mean"/"active_frac": {class_name: [80, T, F]}}}
"""
import argparse
import json
import pickle
from pathlib import Path

import torch

OBJECT_CLASSES = ["Snoopy", "Spongebob", "Pikachu", "Mickey", "Hello Kitty"]


def parse_args():
    p = argparse.ArgumentParser(
        description="Select concept-specific SAE features for one or more objects."
    )
    p.add_argument("--latents_path", type=str, required=True)
    p.add_argument(
        "--target_concept",
        type=str,
        default="",
        help="Target object class. If empty, run for all five objects.",
    )
    p.add_argument(
        "--target_concepts",
        type=str,
        default="",
        help=(
            "Comma-separated targets for joint erasure, e.g. "
            "'Snoopy,Hello Kitty'. Each target receives up to --top_n features."
        ),
    )
    p.add_argument(
        "--selection_method",
        choices=["balanced", "precision", "legacy"],
        default="balanced",
        help="balanced selects a feature set for erasing; precision keeps only very pure features.",
    )
    p.add_argument(
        "--ranking_stat",
        choices=["mean", "top_mean", "max"],
        default="top_mean",
        help="Activation statistic used for target-vs-other ranking when available.",
    )
    p.add_argument("--top_k_per_step", type=int, default=32)
    p.add_argument(
        "--top_n",
        type=int,
        default=10,
        help="Keep top-N features by template-aligned diff score (after filters).",
    )
    p.add_argument(
        "--other_aggregate",
        choices=["max", "mean"],
        default="max",
        help="How to combine other classes at the same template index.",
    )
    p.add_argument(
        "--min_template_win_rate",
        type=float,
        default=0.65,
        help="Keep f only if target beats others on this fraction of templates.",
    )
    p.add_argument(
        "--min_point_win_rate",
        type=float,
        default=0.45,
        help="Keep f only if target beats others on this fraction of template-step pairs.",
    )
    p.add_argument(
        "--min_target_share",
        type=float,
        default=0.32,
        help="Require target / (target + all other objects) activation share above this value.",
    )
    p.add_argument(
        "--min_mean_diff",
        type=float,
        default=0.02,
        help="Require mean template-aligned diff > this value.",
    )
    p.add_argument(
        "--min_margin_ratio",
        type=float,
        default=0.05,
        help="Require mean diff divided by target mean activation above this value.",
    )
    p.add_argument(
        "--max_other_to_target",
        type=float,
        default=0.8,
        help="Require max other-class mean activation / target mean activation below this value.",
    )
    p.add_argument(
        "--min_target_activation_rate",
        type=float,
        default=0.0,
        help="Require activation on at least this fraction of target template-step pairs.",
    )
    p.add_argument(
        "--max_other_activation_rate",
        type=float,
        default=1.0,
        help=(
            "Require every non-target object to activate on at most this fraction "
            "of template-step pairs. Use a value below 1 for strict specificity."
        ),
    )
    p.add_argument(
        "--diversity_penalty",
        type=float,
        default=0.0,
        help="Greedy penalty for features with similar target template-step profiles.",
    )
    p.add_argument(
        "--min_spatial_focus",
        type=float,
        default=0.0,
        help="Optional filter using top_mean/mean. Only active for v2 gather files.",
    )
    p.add_argument("--max_features", type=int, default=0, help="Optional cap (0 = no cap).")
    p.add_argument("--save_path", type=str, default="")
    return p.parse_args()


def weighted_topk_scores(acts, top_k):
    """acts: [num_prompts, T, F] -> scores [F]"""
    per_step = acts.sum(dim=0)
    num_steps, num_features = per_step.shape
    freq = torch.zeros(num_features, dtype=torch.float32)
    for t in range(num_steps):
        scores = per_step[t]
        active = torch.where(scores > 0)[0]
        if active.numel() == 0:
            continue
        k = min(top_k, active.numel())
        top_ids = active[torch.topk(scores[active], k=k).indices]
        freq[top_ids] += 1.0
    return per_step.sum(dim=0) * (freq / num_steps)


def normalize_payload(payload, ranking_stat):
    if isinstance(payload, dict) and "stats" in payload:
        stats = payload["stats"]
        if ranking_stat not in stats:
            print(
                f"[WARN] ranking_stat={ranking_stat!r} is not in pkl; "
                "falling back to 'mean'."
            )
            ranking_stat = "mean"
        data = stats[ranking_stat]
        return {
            "data": data,
            "all_stats": stats,
            "ranking_stat": ranking_stat,
            "format": "v2",
            "metadata": {k: v for k, v in payload.items() if k != "stats"},
        }
    return {
        "data": payload,
        "all_stats": {"mean": payload},
        "ranking_stat": "mean",
        "format": "legacy",
        "metadata": {},
    }


def get_stat(all_stats, name, fallback):
    return all_stats[name] if name in all_stats else fallback


def parse_concept_names(raw):
    return [name.strip() for name in str(raw).split(",") if name.strip()]


def build_template_aligned_diff(
    data, target_concept, other_aggregate="max", other_names=None
):
    """Same template index across classes: target minus other-class baseline."""
    others = (
        list(other_names)
        if other_names is not None
        else [name for name in data if name != target_concept]
    )
    if not others:
        raise ValueError(f"No other classes besides {target_concept!r}")
    target = data[target_concept].float()
    stacked = torch.stack([data[name].float() for name in others], dim=0)
    if other_aggregate == "mean":
        baseline = stacked.mean(dim=0)
    else:
        baseline = stacked.max(dim=0).values
    return target - baseline, others


def diff_feature_stats(diff):
    per_template = diff.mean(dim=1)
    win_rate = (per_template > 0).float().mean(dim=0)
    point_win_rate = (diff > 0).float().mean(dim=(0, 1))
    mean_diff = diff.mean(dim=(0, 1))
    total_positive = diff.clamp_min(0).sum(dim=(0, 1))
    return win_rate, point_win_rate, mean_diff, total_positive


def target_specificity_stats(data, target_concept, other_names, diff):
    target = data[target_concept].float().clamp_min(0)
    others = torch.stack([data[name].float().clamp_min(0) for name in other_names], dim=0)
    target_sum = target.sum(dim=(0, 1))
    other_sum = others.sum(dim=(0, 1, 2))
    target_share = target_sum / (target_sum + other_sum + 1e-8)
    target_mean = target.mean(dim=(0, 1))
    max_other_mean = others.mean(dim=(1, 2)).max(dim=0).values
    mean_diff = diff.mean(dim=(0, 1))
    margin_ratio = mean_diff / (target_mean.abs() + 1e-8)
    other_to_target = max_other_mean / (target_mean.abs() + 1e-8)
    target_activation_rate = (target > 0).float().mean(dim=(0, 1))
    other_activation_rates = (others > 0).float().mean(dim=(1, 2))
    max_other_activation_rate = other_activation_rates.max(dim=0).values
    return (
        target_share,
        target_mean,
        max_other_mean,
        margin_ratio,
        other_to_target,
        target_activation_rate,
        max_other_activation_rate,
    )


def per_class_feature_stats(data, all_stats, fid):
    """Auditable activation statistics for one feature in every gathered class."""
    active_frac_stats = all_stats.get("active_frac")
    result = {}
    for name, acts in data.items():
        values = acts[..., fid].float().clamp_min(0)
        row = {
            "mean_activation": float(values.mean().item()),
            "point_activation_rate": float((values > 0).float().mean().item()),
        }
        if active_frac_stats is not None and name in active_frac_stats:
            row["mean_spatial_active_frac"] = float(
                active_frac_stats[name][..., fid].float().mean().item()
            )
        result[name] = row
    return result


def spatial_focus_stats(all_stats, data, target_concept, other_names):
    mean_stats = get_stat(all_stats, "mean", data)
    top_stats = get_stat(all_stats, "top_mean", mean_stats)
    max_stats = get_stat(all_stats, "max", top_stats)

    target_mean = mean_stats[target_concept].float().mean(dim=(0, 1))
    target_top = top_stats[target_concept].float().mean(dim=(0, 1))
    target_max = max_stats[target_concept].float().mean(dim=(0, 1))
    spatial_focus = target_top / (target_mean.abs() + 1e-8)

    other_top = torch.stack([top_stats[name].float() for name in other_names], dim=0)
    target_top_sum = top_stats[target_concept].float().clamp_min(0).sum(dim=(0, 1))
    other_top_sum = other_top.clamp_min(0).sum(dim=(0, 1, 2))
    top_target_share = target_top_sum / (target_top_sum + other_top_sum + 1e-8)
    return spatial_focus, top_target_share, target_top, target_max


def precision_scores(base_score, target_share, win_rate, point_win_rate, spatial_focus=None):
    baseline_share = 0.2
    share_gain = (target_share / baseline_share).clamp_min(0)
    score = base_score * share_gain.pow(2) * win_rate.clamp_min(0).pow(2) * point_win_rate.clamp_min(0)
    if spatial_focus is not None:
        score = score * spatial_focus.clamp_min(1.0).sqrt()
    return score


def feature_profiles(diff):
    positive = diff.clamp_min(0)
    profiles = positive.reshape(-1, positive.shape[-1]).T.float()
    norms = profiles.norm(dim=1, keepdim=True).clamp_min(1e-8)
    return profiles / norms


def greedy_diverse_select(order, eligible, profiles, top_n, diversity_penalty):
    selected = []
    selected_profiles = []
    for fid in order.tolist():
        if not eligible[fid]:
            continue
        if selected_profiles and diversity_penalty > 0:
            profile = profiles[fid]
            similarity = torch.stack([(profile * p).sum() for p in selected_profiles]).max()
            if similarity > 1.0 - diversity_penalty:
                continue
        selected.append(fid)
        selected_profiles.append(profiles[fid])
        if len(selected) >= top_n:
            break
    return selected


def select_for_concept(
    data,
    all_stats,
    target_concept,
    top_k,
    other_aggregate,
    top_n,
    max_features,
    min_template_win_rate,
    min_point_win_rate,
    min_target_share,
    min_mean_diff,
    min_margin_ratio,
    max_other_to_target,
    min_target_activation_rate,
    max_other_activation_rate,
    selection_method,
    diversity_penalty,
    min_spatial_focus,
    other_names=None,
):
    if target_concept not in data:
        raise KeyError(f"Expected key {target_concept!r}; available keys: {list(data.keys())}")

    diff, deconcept_names = build_template_aligned_diff(
        data,
        target_concept,
        other_aggregate=other_aggregate,
        other_names=other_names,
    )
    positive = diff.clamp_min(0)
    diff_score = weighted_topk_scores(positive, top_k)
    win_rate, point_win_rate, mean_diff, total_positive = diff_feature_stats(diff)
    (
        target_share,
        target_mean,
        max_other_mean,
        margin_ratio,
        other_to_target,
        target_activation_rate,
        max_other_activation_rate_by_feature,
    ) = target_specificity_stats(data, target_concept, deconcept_names, diff)
    spatial_focus, top_target_share, target_top_mean, target_max_mean = spatial_focus_stats(
        all_stats, data, target_concept, deconcept_names
    )

    if selection_method == "legacy":
        score = diff_score
        eligible = (
            (score > 0)
            & (win_rate >= min_template_win_rate)
            & (mean_diff > min_mean_diff)
        )
    else:
        score = precision_scores(
            diff_score,
            target_share,
            win_rate,
            point_win_rate,
            spatial_focus=spatial_focus if selection_method == "balanced" else None,
        )
        eligible = (
            (diff_score > 0)
            & (win_rate >= min_template_win_rate)
            & (point_win_rate >= min_point_win_rate)
            & (target_share >= min_target_share)
            & (mean_diff > min_mean_diff)
            & (margin_ratio >= min_margin_ratio)
            & (other_to_target <= max_other_to_target)
            & (target_activation_rate >= min_target_activation_rate)
            & (max_other_activation_rate_by_feature <= max_other_activation_rate)
            & (spatial_focus >= min_spatial_focus)
        )

    eligible_count = int(eligible.sum().item())

    if eligible.any():
        order = score.argsort(descending=True)
        if selection_method == "balanced":
            selected = greedy_diverse_select(
                order=order,
                eligible=eligible,
                profiles=feature_profiles(diff),
                top_n=top_n,
                diversity_penalty=diversity_penalty,
            )
            if len(selected) < top_n:
                for fid in order.tolist():
                    if eligible[fid] and fid not in selected:
                        selected.append(fid)
                    if len(selected) >= top_n:
                        break
        else:
            selected = []
            for fid in order.tolist():
                if not eligible[fid]:
                    continue
                selected.append(fid)
                if len(selected) >= top_n:
                    break
    else:
        order = score.argsort(descending=True)
        selected = [
            fid for fid in order.tolist()
            if diff_score[fid] > 0
            and win_rate[fid] >= min_template_win_rate
            and (
                selection_method == "legacy"
                or point_win_rate[fid] >= min_point_win_rate
            )
            and (
                selection_method == "legacy"
                or target_share[fid] >= min_target_share
            )
            and mean_diff[fid] > min_mean_diff
            and (
                selection_method == "legacy"
                or margin_ratio[fid] >= min_margin_ratio
            )
            and (
                selection_method == "legacy"
                or other_to_target[fid] <= max_other_to_target
            )
            and (
                selection_method == "legacy"
                or target_activation_rate[fid] >= min_target_activation_rate
            )
            and (
                selection_method == "legacy"
                or max_other_activation_rate_by_feature[fid]
                <= max_other_activation_rate
            )
            and (
                selection_method == "legacy"
                or spatial_focus[fid] >= min_spatial_focus
            )
        ][:top_n]

    if max_features > 0:
        selected = selected[:max_features]

    per_feature = {}
    for fid in selected:
        per_feature[str(int(fid))] = {
            "score": float(score[fid].item()),
            "diff_score": float(diff_score[fid].item()),
            "win_rate": float(win_rate[fid].item()),
            "point_win_rate": float(point_win_rate[fid].item()),
            "mean_diff": float(mean_diff[fid].item()),
            "total_positive_diff": float(total_positive[fid].item()),
            "target_share": float(target_share[fid].item()),
            "target_mean": float(target_mean[fid].item()),
            "max_other_mean": float(max_other_mean[fid].item()),
            "margin_ratio": float(margin_ratio[fid].item()),
            "other_to_target": float(other_to_target[fid].item()),
            "target_activation_rate": float(target_activation_rate[fid].item()),
            "max_other_activation_rate": float(
                max_other_activation_rate_by_feature[fid].item()
            ),
            "spatial_focus": float(spatial_focus[fid].item()),
            "top_target_share": float(top_target_share[fid].item()),
            "target_top_mean": float(target_top_mean[fid].item()),
            "target_max_mean": float(target_max_mean[fid].item()),
            "per_class": per_class_feature_stats(data, all_stats, fid),
        }

    meta = {
        "selection_method": selection_method,
        "other_aggregate": other_aggregate,
        "top_n": int(top_n),
        "eligible_features": eligible_count,
        "min_template_win_rate": float(min_template_win_rate),
        "min_point_win_rate": float(min_point_win_rate),
        "min_target_share": float(min_target_share),
        "min_mean_diff": float(min_mean_diff),
        "min_margin_ratio": float(min_margin_ratio),
        "max_other_to_target": float(max_other_to_target),
        "min_target_activation_rate": float(min_target_activation_rate),
        "max_other_activation_rate": float(max_other_activation_rate),
        "diversity_penalty": float(diversity_penalty),
        "min_spatial_focus": float(min_spatial_focus),
        "selected_size": len(selected),
        "per_feature": per_feature,
    }
    return {
        "target_concept": target_concept,
        "deconcept_concepts": deconcept_names,
        "concept_prompts": int(data[target_concept].shape[0]),
        "feature_idxs": selected,
        "feature_idxs_str": ",".join(str(fid) for fid in selected),
        "meta": meta,
        "scores": {"score": score, "diff_score": diff_score},
    }


def print_result(result, args):
    target = result["target_concept"]
    meta = result["meta"]
    stats = meta["per_feature"]
    score = result["scores"]["score"]

    print(f"=== {target} ===")
    print(f"prompts per class: {result['concept_prompts']}")
    print(f"others: {', '.join(result['deconcept_concepts'])}")
    print(
        f"diff = target - {args.other_aggregate}(others) at each template; "
        f"score = weighted_topk(ReLU(diff))"
    )
    print(
        f"eligible (score>0, win_rate>={args.min_template_win_rate}, "
        f"point_win_rate>={args.min_point_win_rate}, "
        f"target_share>={args.min_target_share}, "
        f"mean_diff>{args.min_mean_diff}, "
        f"margin_ratio>={args.min_margin_ratio}, "
        f"other_to_target<={args.max_other_to_target}, "
        f"target_active>={args.min_target_activation_rate}, "
        f"other_active<={args.max_other_activation_rate}, "
        f"spatial_focus>={args.min_spatial_focus}) -> {meta['eligible_features']} features"
    )
    print(f"top {args.top_n} by {args.selection_method} score -> {meta['selected_size']} features")
    print(f"\n--feature_idxs {result['feature_idxs_str']}\n")
    for rank, fid in enumerate(result["feature_idxs"], start=1):
        st = stats.get(str(fid), {})
        print(
            f"  #{rank}  f{fid:4d}  score={score[fid].item():.1f}  "
            f"diff_score={st.get('diff_score', 0):.1f}  "
            f"win_rate={st.get('win_rate', 0):.0%}  "
            f"point_win={st.get('point_win_rate', 0):.0%}  "
            f"share={st.get('target_share', 0):.2f}  "
            f"target_active={st.get('target_activation_rate', 0):.0%}  "
            f"other_active={st.get('max_other_activation_rate', 0):.0%}  "
            f"focus={st.get('spatial_focus', 0):.2f}  "
            f"mean_diff={st.get('mean_diff', 0):.3f}"
        )
    print()


def method_description(args):
    return (
        f"{args.selection_method} template-aligned score: target - {args.other_aggregate}(others), "
        f"weighted_topk(ReLU(diff)), target-share and win-rate penalties, top_{args.top_n}, "
        f"win_rate>={args.min_template_win_rate}, "
        f"point_win_rate>={args.min_point_win_rate}, "
        f"target_share>={args.min_target_share}, "
        f"mean_diff>{args.min_mean_diff}, "
        f"margin_ratio>={args.min_margin_ratio}, "
        f"other_to_target<={args.max_other_to_target}, "
        f"target_activation_rate>={args.min_target_activation_rate}, "
        f"max_other_activation_rate<={args.max_other_activation_rate}, "
        f"spatial_focus>={args.min_spatial_focus}, "
        f"ranking_stat={args.ranking_stat}"
    )


def main():
    args = parse_args()
    with open(args.latents_path, "rb") as f:
        payload = pickle.load(f)
    normalized = normalize_payload(payload, args.ranking_stat)
    data = normalized["data"]
    all_stats = normalized["all_stats"]
    args.ranking_stat = normalized["ranking_stat"]
    print(f"[INFO] loaded {normalized['format']} activation file; ranking_stat={args.ranking_stat}")

    class_names = [name for name in OBJECT_CLASSES if name in data]
    if not class_names:
        class_names = list(data.keys())

    sample = next(iter(data.values()))
    if sample.shape[-1] != 1280:
        print(
            f"[WARN] Expected 1280 SAE features (expansion_factor=1), "
            f"got {sample.shape[-1]}."
        )
    concept_type = normalized["metadata"].get("concept_type", "object")
    expected_prompts = 30 if concept_type == "style" else 80
    if sample.shape[0] != expected_prompts:
        print(
            f"[WARN] Expected {expected_prompts} prompts per {concept_type} class, "
            f"got {sample.shape[0]}."
        )

    if args.target_concepts and args.target_concept:
        raise ValueError("Use only one of --target_concept and --target_concepts")
    if args.target_concepts:
        targets = parse_concept_names(args.target_concepts)
        if len(targets) < 2:
            raise ValueError("--target_concepts requires at least two comma-separated names")
    elif args.target_concept:
        targets = [args.target_concept]
    else:
        targets = class_names

    duplicates = sorted({name for name in targets if targets.count(name) > 1})
    if duplicates:
        raise ValueError(f"Duplicate target concepts: {duplicates}")
    missing = [name for name in targets if name not in data]
    if missing:
        raise KeyError(f"Unknown target concepts {missing}; available keys: {list(data.keys())}")

    joint_mode = bool(args.target_concepts)
    non_targets = [name for name in data if name not in targets] if joint_mode else None
    if joint_mode and not non_targets:
        raise ValueError("Joint selection needs at least one non-target class for specificity")
    if joint_mode:
        print(
            f"[INFO] joint targets: {', '.join(targets)}; "
            f"specificity negatives: {', '.join(non_targets)}"
        )

    results = {}
    for target in targets:
        results[target] = select_for_concept(
            data=data,
            all_stats=all_stats,
            target_concept=target,
            top_k=args.top_k_per_step,
            other_aggregate=args.other_aggregate,
            top_n=args.top_n,
            max_features=args.max_features,
            min_template_win_rate=args.min_template_win_rate,
            min_point_win_rate=args.min_point_win_rate,
            min_target_share=args.min_target_share,
            min_mean_diff=args.min_mean_diff,
            min_margin_ratio=args.min_margin_ratio,
            max_other_to_target=args.max_other_to_target,
            min_target_activation_rate=args.min_target_activation_rate,
            max_other_activation_rate=args.max_other_activation_rate,
            selection_method=args.selection_method,
            diversity_penalty=args.diversity_penalty,
            min_spatial_focus=args.min_spatial_focus,
            other_names=non_targets,
        )
        print_result(results[target], args)

    combined_feature_idxs = []
    for target in targets:
        for fid in results[target]["feature_idxs"]:
            if fid not in combined_feature_idxs:
                combined_feature_idxs.append(fid)
    if joint_mode:
        selected_counts = ", ".join(
            f"{name}={len(results[name]['feature_idxs'])}" for name in targets
        )
        print("=== Combined multi-concept feature set ===")
        print(f"targets: {', '.join(targets)}")
        print(f"selected per target: {selected_counts}")
        print(f"unique union: {len(combined_feature_idxs)}")
        print(f"\n--feature_idxs {','.join(str(fid) for fid in combined_feature_idxs)}\n")

    if args.save_path:
        save_path = Path(args.save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "latents_path": args.latents_path,
            "concept_type": concept_type,
            "method": method_description(args),
            "other_aggregate": args.other_aggregate,
            "selection_method": args.selection_method,
            "ranking_stat": args.ranking_stat,
            "top_n": args.top_n,
            "top_n_per_concept": args.top_n,
            "target_concepts": targets,
            "joint_selection": joint_mode,
            "non_target_concepts": non_targets if joint_mode else [],
            "min_template_win_rate": args.min_template_win_rate,
            "min_point_win_rate": args.min_point_win_rate,
            "min_target_share": args.min_target_share,
            "min_mean_diff": args.min_mean_diff,
            "min_margin_ratio": args.min_margin_ratio,
            "max_other_to_target": args.max_other_to_target,
            "min_target_activation_rate": args.min_target_activation_rate,
            "max_other_activation_rate": args.max_other_activation_rate,
            "diversity_penalty": args.diversity_penalty,
            "min_spatial_focus": args.min_spatial_focus,
            "objects": {
                name: {
                    "target_concept": res["target_concept"],
                    "deconcept_concepts": res["deconcept_concepts"],
                    "concept_prompts": res["concept_prompts"],
                    "feature_idxs": res["feature_idxs"],
                    "feature_idxs_str": res["feature_idxs_str"],
                    "meta": {k: v for k, v in res["meta"].items() if k != "per_feature"},
                    "feature_stats": res["meta"]["per_feature"],
                }
                for name, res in results.items()
            },
        }
        if len(results) == 1 or joint_mode:
            payload["feature_idxs"] = combined_feature_idxs
            payload["feature_idxs_str"] = ",".join(
                str(fid) for fid in combined_feature_idxs
            )
        save_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[OK] saved to {save_path}")


if __name__ == "__main__":
    main()
