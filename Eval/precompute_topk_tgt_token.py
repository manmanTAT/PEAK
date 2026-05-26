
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
import json
import pickle
import argparse

import torch
import torch.nn.functional as F


def parse_top_ks(x):
    x = str(x).strip()
    if x.startswith("["):
        return [int(v) for v in json.loads(x)]
    return [int(v.strip()) for v in x.split(",") if v.strip()]


def weighted_frequency_score(z, eps=0.0):
    """
    z: [P, F]
       P = token/spatial positions
       F = SAE latents/features

    return:
       score: [F]
    """
    z = z.float()

    # Paper: L2 normalization is applied to SAE activations.
    z_norm = F.normalize(z, p=2, dim=-1)

    # Paper Eq. 4:
    # f_i = sum_j I(Z_norm[j, i] > 0)
    freq = (z_norm > eps).sum(dim=0).float()  # [F]

    # Paper Eq. 5:
    # s_i = f_i * mean_j Z_norm[j, i]
    mean_act = z_norm.mean(dim=0)             # [F]
    score = freq * mean_act                   # [F]

    return score


@torch.no_grad()
def compute_scores_one_timestep(concept_latents, deconcept_latents, timestep, eps=0.0):
    """
    concept_latents:   [N, T, P, F]
    deconcept_latents: [N, T, P, F]

    return:
        final_scores: [F]
            Sum of concept weighted-frequency scores over pairs where
            feature is concept-specific.

        pair_freq: [F]
            Number of pairs where feature is concept-specific.

        concept_score_sum: [F]
            Sum of concept scores over all pairs.

        deconcept_score_sum: [F]
            Sum of deconcept scores over all pairs.
    """
    num_pairs = concept_latents.shape[0]
    num_features = concept_latents.shape[-1]

    final_scores = torch.zeros(num_features, dtype=torch.float32)
    pair_freq = torch.zeros(num_features, dtype=torch.float32)

    concept_score_sum = torch.zeros(num_features, dtype=torch.float32)
    deconcept_score_sum = torch.zeros(num_features, dtype=torch.float32)

    for pair_idx in range(num_pairs):
        # [P, F]
        z_c = concept_latents[pair_idx, timestep]
        z_d = deconcept_latents[pair_idx, timestep]

        s_c = weighted_frequency_score(z_c, eps=eps)  # [F]
        s_d = weighted_frequency_score(z_d, eps=eps)  # [F]

        concept_score_sum += s_c.cpu()
        deconcept_score_sum += s_d.cpu()

        # Paper Eq. 6:
        # N_C = {i : s_c_i > 0 and s_d_i = 0}
        #
        # eps version:
        # s_c_i > eps and s_d_i <= eps
        pair_specific_mask = (s_c > eps) & (s_d <= eps)

        final_scores[pair_specific_mask.cpu()] += s_c[pair_specific_mask].cpu()
        pair_freq[pair_specific_mask.cpu()] += 1.0

    return final_scores, pair_freq, concept_score_sum, deconcept_score_sum


@torch.no_grad()
def precompute_topk_for_all_timesteps(
    concept_latents,
    deconcept_latents,
    top_k,
    eps=0.0,
):
    """
    For every timestep:
      compute paper-style concept-specific feature scores
      select top-k features by final score
      build sparse normalized proto_tgt
    """
    num_steps = concept_latents.shape[1]
    num_features = concept_latents.shape[-1]

    result = {}

    for timestep in range(num_steps):
        final_scores, pair_freq, concept_score_sum, deconcept_score_sum = compute_scores_one_timestep(
            concept_latents=concept_latents,
            deconcept_latents=deconcept_latents,
            timestep=timestep,
            eps=eps,
        )

        # Candidate features are those that satisfy paper condition in at least one pair.
        candidate_mask = final_scores > eps
        candidate_idxs = torch.where(candidate_mask)[0]
        candidate_scores = final_scores[candidate_idxs]

        if candidate_idxs.numel() == 0:
            feature_idxs = torch.empty(0, dtype=torch.long)
            feature_vals = torch.empty(0, dtype=torch.float32)
            threshold = 0.0
        else:
            k = min(int(top_k), candidate_idxs.numel())

            selected_scores, order = torch.topk(
                candidate_scores,
                k=k,
                largest=True,
            )

            feature_idxs = candidate_idxs[order]
            feature_vals = selected_scores
            threshold = float(selected_scores[-1].item())

        # Sparse prototype: only selected concept-specific features are non-zero.
        proto_tgt = torch.zeros(num_features, dtype=torch.float32)
        proto_tgt[feature_idxs] = feature_vals

        if proto_tgt.abs().sum() > 0:
            proto_tgt = F.normalize(proto_tgt.unsqueeze(0), dim=-1)
        else:
            proto_tgt = proto_tgt.unsqueeze(0)

        result[int(timestep)] = {
            "timestep_idx": int(timestep),
            "top_k": int(top_k),
            "threshold": float(threshold),

            # Main paper-style ranking score.
            # final_scores[i] = sum of s_c over pairs where feature i satisfies:
            #                   s_c > eps and s_d <= eps
            "feature_scores": final_scores.cpu(),

            # Selected top-k concept-specific features.
            "feature_idxs": feature_idxs.cpu(),
            "feature_vals": feature_vals.cpu(),

            # Sparse normalized prototype.
            "proto_tgt": proto_tgt.cpu(),

            # Diagnostics.
            "pair_freq": pair_freq.cpu(),
            "concept_score_sum": concept_score_sum.cpu(),
            "deconcept_score_sum": deconcept_score_sum.cpu(),

            "score_type": "paper_pair_specific_weighted_frequency",
            "eps": float(eps),
            "num_candidates": int(candidate_idxs.numel()),
        }

        max_score = float(final_scores.max().item()) if final_scores.numel() else 0.0
        max_pair_freq = float(pair_freq.max().item()) if pair_freq.numel() else 0.0

        print(
            f"[top_k={top_k}] "
            f"timestep={timestep} "
            f"candidates={candidate_idxs.numel()} "
            f"selected={feature_idxs.numel()} "
            f"threshold={threshold:.6g} "
            f"max_score={max_score:.6g} "
            f"max_pair_freq={max_pair_freq:.0f}"
        )

    return result


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--latents_path", type=str, required=True)
    parser.add_argument("--save_path", type=str, required=True)

    parser.add_argument("--target_concept", type=str, default="nudity")
    parser.add_argument("--deconcept_concept", type=str, default="no_nudity")

    parser.add_argument("--top_ks", type=parse_top_ks, default=[32])
    parser.add_argument("--eps", type=float, default=0.0)

    args = parser.parse_args()

    with open(args.latents_path, "rb") as f:
        latents_dict = pickle.load(f)

    concept_latents = latents_dict[args.target_concept]   #[prompts,timesteps,tokens,features]
    deconcept_latents = latents_dict[args.deconcept_concept]

    # This script assumes you already saved [N, T, P, F].
    assert concept_latents.dim() == 4, "concept_latents must be [N, T, P, F]"
    assert deconcept_latents.dim() == 4, "deconcept_latents must be [N, T, P, F]"
    assert concept_latents.shape == deconcept_latents.shape, ("concept and deconcept latents must have the same shape and paired order")

    all_result = {
        "target_concept": args.target_concept,
        "deconcept_concept": args.deconcept_concept,
        "score_type": "paper_pair_specific_weighted_frequency",
        "eps": float(args.eps),
        "target_shape": tuple(concept_latents.shape),
        "deconcept_shape": tuple(deconcept_latents.shape),
        "top_ks": {},
    }

    for top_k in args.top_ks:
        all_result["top_ks"][str(top_k)] = precompute_topk_for_all_timesteps(
            concept_latents=concept_latents,
            deconcept_latents=deconcept_latents,
            top_k=top_k,
            eps=args.eps,
        )

    save_dir = os.path.dirname(args.save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    torch.save(all_result, args.save_path)
    print(f"[OK] saved to: {args.save_path}")


if __name__ == "__main__":
    main()

"""
SAE_NAME="batch_topk_expansion_factor16_k32_multi_topkFalse_auxk_alpha0.03125"
HOOK_POINT="unet.up_blocks.1.attentions.1"
SAE_LATENT_NAME="nudity_pair_token_guidance_scale_7.5_${HOOK_POINT}.pkl"

CUDA_VISIBLE_DEVICES=5 python Eval/precompute_topk_tgt_token.py \
  --latents_path "/data/jiangman/PEAK/sae-activations/nudity/${SAE_NAME}/${SAE_LATENT_NAME}" \
  --target_concept nudity \
  --deconcept_concept no_nudity \
  --top_ks "1,2,3,4,5,6,7,8,9,10" \
  --eps 0.0 \
  --save_path "/data/jiangman/PEAK/sae-activations/nudity/${SAE_NAME}/precomputed_paper_topk_${SAE_LATENT_NAME}.pt"
"""
