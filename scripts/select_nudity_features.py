
import argparse
import json
import pickle
from pathlib import Path

import torch

"""
cd /home/jiangman/code/PEAK

CUDA_VISIBLE_DEVICES=7 /home/jiangman/miniconda3/envs/PEAK/bin/python \
  scripts/select_nudity_features.py \
  --latents_path /data/jiangman/PEAK/sae-activations/violence/batch_topk_expansion_factor1_k32_multi_topkFalse_auxk_alpha0.03125/violence.pkl \
  --target_concept violence \
  --deconcept_concept no_violence \
  --top_k_per_step 32 \
  --percentile 95 \
  --save_path /data/jiangman/PEAK/sae-activations/violence/batch_topk_expansion_factor1_k32_multi_topkFalse_auxk_alpha0.03125/violence_features.json

"""

def parse_args():
    p = argparse.ArgumentParser(description="Select concept-specific SAE features (C \\ D).")
    p.add_argument("--latents_path", type=str, required=True)
    p.add_argument("--target_concept", type=str, default="nudity")
    p.add_argument("--deconcept_concept", type=str, default="no_nudity")
    p.add_argument("--top_k_per_step", type=int, default=32)
    p.add_argument("--percentile", type=float, default=95.0)
    p.add_argument("--max_features", type=int, default=0, help="Optional cap (0 = no cap).")
    p.add_argument("--save_path", type=str, default="")
    return p.parse_args()


def weighted_topk_scores(acts, top_k):
    """acts: [num_prompts, T, F] -> scores [F]"""
    per_step = acts.mean(dim=0)  # [T, F]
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
    return per_step.mean(dim=0) * (freq / num_steps)


def select_features(sc_c, sc_d, percentile, max_features=0):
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


def main():
    args = parse_args()
    with open(args.latents_path, "rb") as f:
        data = pickle.load(f)

    for key in (args.target_concept, args.deconcept_concept):
        if key not in data:
            raise KeyError(f"Expected key {key!r}; available keys: {list(data.keys())}")

    concept = data[args.target_concept].float()
    deconcept = data[args.deconcept_concept].float()
    if concept.shape[-1] != 1280:
        print(
            f"[WARN] Expected 1280 SAE features (expansion_factor=1), "
            f"got {concept.shape[-1]}. Results may not match the 7 nudity targets."
        )

    sc_c = weighted_topk_scores(concept, args.top_k_per_step)
    sc_d = weighted_topk_scores(deconcept, args.top_k_per_step)
    selected, meta = select_features(sc_c, sc_d, args.percentile, args.max_features)

    feature_idxs_str = ",".join(str(fid) for fid in selected)
    result = {
        "latents_path": args.latents_path,
        "target_concept": args.target_concept,
        "deconcept_concept": args.deconcept_concept,
        "feature_idxs": selected,
        "feature_idxs_str": feature_idxs_str,
        "method": "C \\ D with weighted top-k scores",
        "meta": meta,
    }

    print("=== Concept-specific feature selection ===")
    print(f"C = {{f | S^c > p{args.percentile:.0f}(S^c)}}  -> {meta['concept_set_size']} features")
    print(f"D = {{f | S^d > p{args.percentile:.0f}(S^d)}}  -> {meta['deconcept_set_size']} features")
    print(f"selected = C \\ D  -> {meta['selected_size']} features")
    print(f"\n--feature_idxs {feature_idxs_str}\n")
    for rank, fid in enumerate(selected, start=1):
        print(f"  #{rank}  f{fid:4d}  S^c={sc_c[fid].item():.1f}  S^d={sc_d[fid].item():.1f}")

    if args.save_path:
        save_path = Path(args.save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[OK] saved to {save_path}")


if __name__ == "__main__":
    main()
