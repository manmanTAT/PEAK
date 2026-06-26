"""Run training-free feature zero and save only baseline|intervention combine images."""
import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

PEAK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PEAK))


def parse_feature_idxs(raw):
    if raw.endswith(".json"):
        data = json.loads(Path(raw).read_text(encoding="utf-8"))
        if "feature_idxs" in data:
            return data["feature_idxs"]
        return data["objects"][next(iter(data["objects"]))]["feature_idxs"]
    return [int(x) for x in re.findall(r"\d+", raw)]


def build_snoopy_csv(num_prompts, out_path):
    from utils.template import imagenet_templates

    out_path = Path(out_path)
    rows = []
    for idx, tmpl in enumerate(imagenet_templates[:num_prompts]):
        rows.append(
            {
                "idx": idx,
                "object": "Snoopy",
                "prompt": tmpl.format("Snoopy"),
                "seed": idx,
            }
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["idx", "object", "prompt", "seed"])
        w.writeheader()
        w.writerows(rows)
    return out_path, rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--feature_idxs", required=True, help="Comma list or JSON path")
    p.add_argument("--num_prompts", type=int, default=10)
    p.add_argument("--tag", default="snoopy_first10")
    p.add_argument(
        "--out_dir",
        default="/data/jiangman/PEAK/ablation/zero_intervention",
    )
    p.add_argument("--gpu", default="7")
    p.add_argument("--sae_dir", default=(
        "/data/jiangman/PEAK/sae-ckpts/sae_stable-diffusion-v1-4/"
        "batch_topk_expansion_factor1_k32_multi_topkFalse_auxk_alpha0.03125/step-00210000"
    ))
    p.add_argument("--model_name", default="/data/jiangman/model/stable-diffusion-v1-4")
    p.add_argument("--hook_name", default="unet.up_blocks.1.attentions.1")
    p.add_argument("--batch_size", type=int, default=2)
    args = p.parse_args()

    feature_idxs = parse_feature_idxs(args.feature_idxs)
    feature_str = ",".join(str(x) for x in feature_idxs)
    tmp_csv = PEAK / "data/csv" / f"zero_intervention_{args.tag}.csv"
    build_snoopy_csv(args.num_prompts, tmp_csv)

    tmp_out = Path("/tmp") / f"zero_intervention_{args.tag}"
    if tmp_out.exists():
        shutil.rmtree(tmp_out)

    cmd = [
        sys.executable,
        str(PEAK / "Eval/training_free.py"),
        "--csv_path", str(tmp_csv),
        "--feature_idxs", feature_str,
        "--hook_name", args.hook_name,
        "--sae_dir", args.sae_dir,
        "--model_name", args.model_name,
        "--intervention", "zero",
        "--out_dir", str(tmp_out),
        "--start_idx", "0",
        "--end_idx", str(args.num_prompts),
        "--batch_size", str(args.batch_size),
        "--num_inference_steps", "20",
        "--guidance_scale", "7.5",
        "--seed", "0",
    ]
    env = dict(**__import__("os").environ)
    env["CUDA_VISIBLE_DEVICES"] = args.gpu
    subprocess.run(cmd, check=True, cwd=PEAK, env=env)

    combine_src = tmp_out / "combine"
    save_dir = Path(args.out_dir) / args.tag
    save_dir.mkdir(parents=True, exist_ok=True)
    for src in sorted(combine_src.glob("*.jpg")):
        shutil.copy2(src, save_dir / src.name)

    shutil.rmtree(tmp_out)
    print(f"[OK] saved {len(list(save_dir.glob('*.jpg')))} combine images to {save_dir}")


if __name__ == "__main__":
    main()
