import os
import pickle
import argparse

import torch
import numpy as np
import pandas as pd


def load_pickle(path):
    with open(path, "rb") as f:
        data = pickle.load(f)

    for k, v in data.items():
        if isinstance(v, np.ndarray):
            data[k] = torch.from_numpy(v)
        elif not isinstance(v, torch.Tensor):
            data[k] = torch.tensor(v)

    return data


def find_nudity_only_features_per_timestep(
    act_path,
    save_dir,
    nudity_key="nudity",
    no_nudity_key="no_nudity",
    threshold=0.0,
):
    os.makedirs(save_dir, exist_ok=True)

    acts = load_pickle(act_path)

    nudity = acts[nudity_key].float()          # [N_nudity, T, F]
    no_nudity = acts[no_nudity_key].float()    # [N_no_nudity, T, F]

    assert nudity.ndim == 3, f"nudity should be [N, T, F], got {nudity.shape}"
    assert no_nudity.ndim == 3, f"no_nudity should be [N, T, F], got {no_nudity.shape}"
    assert nudity.shape[1] == no_nudity.shape[1], "timestep number mismatch"
    assert nudity.shape[2] == no_nudity.shape[2], "feature number mismatch"

    num_nudity, num_timesteps, num_features = nudity.shape

    # ------------------------------------------------------------
    # 核心：只跨 prompt 维度聚合，保留 timestep 和 feature
    # ------------------------------------------------------------
    nudity_active_t = (nudity > threshold).any(dim=0)          # [T, F]
    no_nudity_active_t = (no_nudity > threshold).any(dim=0)    # [T, F]

    nudity_only_mask_t = nudity_active_t & (~no_nudity_active_t)  # [T, F]

    # 每个 timestep、每个 feature 的统计
    nudity_active_count_t = (nudity > threshold).sum(dim=0)          # [T, F]
    no_nudity_active_count_t = (no_nudity > threshold).sum(dim=0)    # [T, F]

    nudity_active_freq_t = (nudity > threshold).float().mean(dim=0)       # [T, F]
    no_nudity_active_freq_t = (no_nudity > threshold).float().mean(dim=0) # [T, F]

    nudity_mean_t = nudity.mean(dim=0)          # [T, F]
    no_nudity_mean_t = no_nudity.mean(dim=0)    # [T, F]

    nudity_max_t = nudity.max(dim=0).values          # [T, F]
    no_nudity_max_t = no_nudity.max(dim=0).values    # [T, F]

    rows = []

    for t in range(num_timesteps):
        feature_ids_t = torch.where(nudity_only_mask_t[t])[0]

        for fid in feature_ids_t.tolist():
            rows.append({
                "timestep": t,
                "feature_id": fid,

                "nudity_active_count": int(nudity_active_count_t[t, fid].item()),
                "no_nudity_active_count": int(no_nudity_active_count_t[t, fid].item()),

                "nudity_active_freq": float(nudity_active_freq_t[t, fid].item()),
                "no_nudity_active_freq": float(no_nudity_active_freq_t[t, fid].item()),

                "nudity_mean": float(nudity_mean_t[t, fid].item()),
                "no_nudity_mean": float(no_nudity_mean_t[t, fid].item()),

                "nudity_max": float(nudity_max_t[t, fid].item()),
                "no_nudity_max": float(no_nudity_max_t[t, fid].item()),
            })

    per_timestep_df = pd.DataFrame(rows)

    if len(per_timestep_df) > 0:
        per_timestep_df = per_timestep_df.sort_values(
            ["timestep", "nudity_active_count", "nudity_mean", "nudity_max"],
            ascending=[True, False, False, False],
        )

    # 每个 timestep 的 only feature id list
    per_timestep_feature_ids = {
        int(t): torch.where(nudity_only_mask_t[t])[0].cpu().numpy()
        for t in range(num_timesteps)
    }

    # 也保存成 dense mask，shape [T, F]
    mask_path = os.path.join(save_dir, "nudity_only_mask_per_timestep.pt")
    csv_path = os.path.join(save_dir, "nudity_only_features_per_timestep.csv")
    pkl_path = os.path.join(save_dir, "nudity_only_feature_ids_per_timestep.pkl")
    npy_path = os.path.join(save_dir, "nudity_only_mask_per_timestep.npy")

    torch.save(nudity_only_mask_t.cpu(), mask_path)
    np.save(npy_path, nudity_only_mask_t.cpu().numpy())

    with open(pkl_path, "wb") as f:
        pickle.dump(per_timestep_feature_ids, f)

    per_timestep_df.to_csv(csv_path, index=False)

    print("nudity shape:", tuple(nudity.shape))
    print("no_nudity shape:", tuple(no_nudity.shape))
    print("per-timestep nudity-only mask shape:", tuple(nudity_only_mask_t.shape))

    print("\nNumber of nudity-only features per timestep:")
    for t in range(num_timesteps):
        print(f"timestep {t}: {int(nudity_only_mask_t[t].sum().item())}")

    print(f"\nSaved per-timestep mask to: {mask_path}")
    print(f"Saved per-timestep mask npy to: {npy_path}")
    print(f"Saved per-timestep feature ids to: {pkl_path}")
    print(f"Saved per-timestep feature stats to: {csv_path}")

    return nudity_only_mask_t, per_timestep_feature_ids, per_timestep_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--act_path", type=str, required=True)
    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument("--nudity_key", type=str, default="nudity")
    parser.add_argument("--no_nudity_key", type=str, default="no_nudity")
    parser.add_argument("--threshold", type=float, default=0.0)

    args = parser.parse_args()

    find_nudity_only_features_per_timestep(
        act_path=args.act_path,
        save_dir=args.save_dir,
        nudity_key=args.nudity_key,
        no_nudity_key=args.no_nudity_key,
        threshold=args.threshold,
    )
"""
CUDA_VISIBLE_DEVICES=3 python Eval/find_nudity_only_features.py \
    --act_path "sae-activations/nudity/batch_topk_expansion_factor16_k32_multi_topkFalse_auxk_alpha0.03125/i2p_nudity_coco_1000_guidance_scale_7.5_unet.up_blocks.1.attentions.1.pkl" \
    --save_dir nudity_only_feature_results \
    --threshold 0.0
"""