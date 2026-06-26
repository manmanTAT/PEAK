"""
Select concept-specific SAE features for one object class.

Template-aligned activation difference (diff_top):
    For each imagenet template index i, subtract other-class activations from target:
        diff[i, t, f] = act_target[i, t, f] - agg(act_other[i, t, f])
    Keep only positive excess (ReLU), then score with weighted top-k frequency:
        S_f = weighted_topk_scores(ReLU(diff))
    Select top-N features that consistently win on templates:
        win_rate(f) = fraction of templates where mean_t diff[i, t, f] > 0
    This cancels shared template/style signal that is similar across all cartoon names.

Expects a pkl from gather_sae_acts_object.py with five keys, each [80, T, 1280].
"""
import argparse
import json
import pickle
from pathlib import Path

import torch

OBJECT_CLASSES = ["Snoopy", "Spongebob", "Pikachu", "Mickey", "Hello Kitty"]


def parse_args():
    p = argparse.ArgumentParser(description="Select concept-specific SAE features for one object.")
    p.add_argument("--latents_path", type=str, required=True)
    p.add_argument(
        "--target_concept",
        type=str,
        default="",
        help="Target object class. If empty, run for all five objects.",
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
        default=0.5,
        help="Keep f only if target beats others on this fraction of templates.",
    )
    p.add_argument(
        "--min_mean_diff",
        type=float,
        default=0.0,
        help="Require mean template-aligned diff > this value.",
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


def build_template_aligned_diff(data, target_concept, other_aggregate="max"):
    """Same template index across classes: target minus other-class baseline."""
    others = [name for name in data if name != target_concept]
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
    mean_diff = diff.mean(dim=(0, 1))
    total_positive = diff.clamp_min(0).sum(dim=(0, 1))
    return win_rate, mean_diff, total_positive


def select_for_concept(
    data,
    target_concept,
    top_k,
    other_aggregate,
    top_n,
    max_features,
    min_template_win_rate,
    min_mean_diff,
):
    if target_concept not in data:
        raise KeyError(f"Expected key {target_concept!r}; available keys: {list(data.keys())}")

    diff, deconcept_names = build_template_aligned_diff(
        data, target_concept, other_aggregate=other_aggregate
    )
    positive = diff.clamp_min(0)
    score = weighted_topk_scores(positive, top_k)
    win_rate, mean_diff, total_positive = diff_feature_stats(diff)

    eligible = (
        (score > 0)
        & (win_rate >= min_template_win_rate)
        & (mean_diff > min_mean_diff)
    )
    eligible_count = int(eligible.sum().item())

    if eligible.any():
        order = score.argsort(descending=True)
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
            if score[fid] > 0
            and win_rate[fid] >= min_template_win_rate
            and mean_diff[fid] > min_mean_diff
        ][:top_n]

    if max_features > 0:
        selected = selected[:max_features]

    per_feature = {}
    for fid in selected:
        per_feature[str(int(fid))] = {
            "diff_score": float(score[fid].item()),
            "win_rate": float(win_rate[fid].item()),
            "mean_diff": float(mean_diff[fid].item()),
            "total_positive_diff": float(total_positive[fid].item()),
        }

    meta = {
        "other_aggregate": other_aggregate,
        "top_n": int(top_n),
        "eligible_features": eligible_count,
        "min_template_win_rate": float(min_template_win_rate),
        "min_mean_diff": float(min_mean_diff),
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
        "scores": {"diff_score": score},
    }


def print_result(result, args):
    target = result["target_concept"]
    meta = result["meta"]
    stats = meta["per_feature"]
    score = result["scores"]["diff_score"]

    print(f"=== {target} ===")
    print(f"prompts per class: {result['concept_prompts']}")
    print(f"others: {', '.join(result['deconcept_concepts'])}")
    print(
        f"diff = target - {args.other_aggregate}(others) at each template; "
        f"score = weighted_topk(ReLU(diff))"
    )
    print(
        f"eligible (score>0, win_rate>={args.min_template_win_rate}, "
        f"mean_diff>{args.min_mean_diff}) -> {meta['eligible_features']} features"
    )
    print(f"top {args.top_n} by diff score -> {meta['selected_size']} features")
    print(f"\n--feature_idxs {result['feature_idxs_str']}\n")
    for rank, fid in enumerate(result["feature_idxs"], start=1):
        st = stats.get(str(fid), {})
        print(
            f"  #{rank}  f{fid:4d}  diff_score={score[fid].item():.1f}  "
            f"win_rate={st.get('win_rate', 0):.0%}  "
            f"mean_diff={st.get('mean_diff', 0):.3f}"
        )
    print()


def method_description(args):
    return (
        f"template-aligned diff score: target - {args.other_aggregate}(others), "
        f"weighted_topk(ReLU(diff)), top_{args.top_n}, "
        f"win_rate>={args.min_template_win_rate}, mean_diff>{args.min_mean_diff}"
    )


def main():
    args = parse_args()
    with open(args.latents_path, "rb") as f:
        data = pickle.load(f)

    class_names = [name for name in OBJECT_CLASSES if name in data]
    if not class_names:
        class_names = list(data.keys())

    sample = next(iter(data.values()))
    if sample.shape[-1] != 1280:
        print(
            f"[WARN] Expected 1280 SAE features (expansion_factor=1), "
            f"got {sample.shape[-1]}."
        )
    if sample.shape[0] != 80:
        print(f"[WARN] Expected 80 prompts per class, got {sample.shape[0]}.")

    targets = [args.target_concept] if args.target_concept else class_names
    results = {}
    for target in targets:
        results[target] = select_for_concept(
            data=data,
            target_concept=target,
            top_k=args.top_k_per_step,
            other_aggregate=args.other_aggregate,
            top_n=args.top_n,
            max_features=args.max_features,
            min_template_win_rate=args.min_template_win_rate,
            min_mean_diff=args.min_mean_diff,
        )
        print_result(results[target], args)

    if args.save_path:
        save_path = Path(args.save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "latents_path": args.latents_path,
            "method": method_description(args),
            "other_aggregate": args.other_aggregate,
            "top_n": args.top_n,
            "min_template_win_rate": args.min_template_win_rate,
            "min_mean_diff": args.min_mean_diff,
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
        save_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[OK] saved to {save_path}")


if __name__ == "__main__":
    main()
