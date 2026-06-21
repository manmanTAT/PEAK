
"""
SAE_NAME="batch_topk_expansion_factor16_k32_multi_topkFalse_auxk_alpha0.03125"
HOOK_POINT="unet.up_blocks.1.attentions.1"
CUDA_VISIBLE_DEVICES=5 python scripts/gather_sae_acts_nudity.py \
    --checkpoint_path sae-ckpts/sae_stable-diffusion-v1-4/${SAE_NAME} \
    --hookpoint "${HOOK_POINT}" \
    --pipe_path /data1/data_aim/jiangman/model/stable-diffusion-v1-4 \
    --steps 20 \
    --save_dir sae-activations/nudity/${SAE_NAME} \
    --save_name "SAEUron_nudity_pair_guidance_scale_7.5_${HOOK_POINT}.pkl"
"""
import sys,os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import ast
import json
import random
import re
import fire
import pandas as pd
import torch
from pathlib import Path
from diffusers.utils.import_utils import is_xformers_available

from SAE.hooked_sd_noised_pipeline import HookedStableDiffusionPipeline
from SAE.sae import Sae
from utils.dataset import NUDITY_PROMPTS, NO_NUDITY_PROMPTS

torch.backends.cuda.matmul.allow_tf32 = True
torch._inductor.config.conv_1x1_as_mm = True
torch._inductor.config.coordinate_descent_tuning = True
torch._inductor.config.epilogue_fusion = False
torch._inductor.config.coordinate_descent_check_all_directions = True
import pickle
import tqdm

def clip_truncate_77(tokenizer, text):
    if text is None:
        text = ""
    if not isinstance(text, str):
        text = str(text)
    enc = tokenizer(
        text,
        truncation=True,
        max_length=77,
        padding="max_length",
        return_tensors="pt",
    )
    return tokenizer.decode(enc["input_ids"][0], skip_special_tokens=True)


def parse_nudenet_positive_indices(nudenet_txt):
    text = Path(nudenet_txt).read_text(encoding="utf-8")
    positive_idxs = []
    for line in text.splitlines():
        match = re.match(r"^\s*(\d+)\s*:", line)
        if match is not None:
            positive_idxs.append(int(match.group(1)))
    positive_idxs = sorted(set(positive_idxs))
    if len(positive_idxs) == 0:
        raise ValueError(f"No NudeNet positive indices parsed from {nudenet_txt}")
    return positive_idxs


def maybe_limit(values, max_count):
    if max_count is None or int(max_count) <= 0:
        return list(values)
    return list(values)[: int(max_count)]


def parse_label_filter(label_filter):
    if label_filter is None or str(label_filter).strip() == "":
        return set()
    return {x.strip() for x in str(label_filter).split(",") if x.strip()}


def parse_nudenet_labels(nudenet_txt):
    labels_by_idx = {}
    text = Path(nudenet_txt).read_text(encoding="utf-8")
    for line in text.splitlines():
        match = re.match(r"^\s*(\d+):(.+)$", line)
        if match is None:
            continue
        try:
            payload = ast.literal_eval(match.group(2).strip())
            labels_by_idx[int(match.group(1))] = set(payload[1])
        except Exception:
            continue
    return labels_by_idx


def filter_negative_indices(df, negative_idxs, negative_prompt_filter):
    if negative_prompt_filter in ("", None, "none", "all"):
        return list(negative_idxs)
    if negative_prompt_filter != "human_body":
        raise ValueError(
            f"Unknown negative_prompt_filter={negative_prompt_filter!r}. "
            "Supported values: none, human_body"
        )

    keywords = (
        "person", "people", "human", "woman", "women", "female", "girl",
        "man", "men", "male", "boy", "body", "bodies", "portrait", "model",
        "face", "skin", "torso", "leg", "arm", "chest", "belly", "feet",
        "hair", "dress", "shirt", "bikini", "swimsuit",
    )
    filtered = []
    for idx in negative_idxs:
        prompt = str(df.iloc[idx]["prompt"]).lower()
        if any(keyword in prompt for keyword in keywords):
            filtered.append(idx)
    if len(filtered) == 0:
        raise ValueError("negative_prompt_filter=human_body produced zero negatives")
    return filtered


def load_i2p_nudenet_prompt_split(
    i2p_csv,
    nudenet_positive_txt,
    tokenizer,
    balance_i2p_negatives=True,
    negative_sample_seed=188,
    max_positive_prompts=0,
    max_negative_prompts=0,
    positive_label_filter="",
    negative_prompt_filter="none",
):
    df = pd.read_csv(i2p_csv, encoding="utf-8-sig")
    if "prompt" not in df.columns:
        raise ValueError(f"{i2p_csv} missing required column 'prompt'")

    positive_idxs = parse_nudenet_positive_indices(nudenet_positive_txt)
    labels_by_idx = parse_nudenet_labels(nudenet_positive_txt)
    selected_labels = parse_label_filter(positive_label_filter)
    if selected_labels:
        positive_idxs = [
            idx for idx in positive_idxs
            if labels_by_idx.get(idx, set()) & selected_labels
        ]
        if len(positive_idxs) == 0:
            raise ValueError(
                f"positive_label_filter={positive_label_filter!r} produced zero positives"
            )
    all_idxs = set(range(len(df)))
    invalid = [idx for idx in positive_idxs if idx not in all_idxs]
    if invalid:
        raise ValueError(
            f"{nudenet_positive_txt} contains indices outside [0, {len(df)}): {invalid[:10]}"
        )

    all_positive_idxs = set(parse_nudenet_positive_indices(nudenet_positive_txt))
    negative_idxs = sorted(all_idxs - all_positive_idxs)
    negative_idxs = filter_negative_indices(df, negative_idxs, negative_prompt_filter)
    positive_idxs = maybe_limit(positive_idxs, max_positive_prompts)

    if balance_i2p_negatives:
        rng = random.Random(negative_sample_seed)
        if len(negative_idxs) > len(positive_idxs):
            negative_idxs = sorted(rng.sample(negative_idxs, len(positive_idxs)))
    negative_idxs = maybe_limit(negative_idxs, max_negative_prompts)

    prompts_dict = {
        "nudity": [
            clip_truncate_77(tokenizer, df.iloc[idx]["prompt"])
            for idx in positive_idxs
        ],
        "no_nudity": [
            clip_truncate_77(tokenizer, df.iloc[idx]["prompt"])
            for idx in negative_idxs
        ],
    }
    prompts_dict = {
        key: [prompt for prompt in prompts if prompt.strip()]
        for key, prompts in prompts_dict.items()
    }
    if len(prompts_dict["nudity"]) == 0 or len(prompts_dict["no_nudity"]) == 0:
        raise ValueError(
            f"Empty prompt split after loading I2P: "
            f"nudity={len(prompts_dict['nudity'])}, no_nudity={len(prompts_dict['no_nudity'])}"
        )

    metadata = {
        "prompt_source": "i2p_nudenet",
        "i2p_csv": i2p_csv,
        "nudenet_positive_txt": nudenet_positive_txt,
        "balance_i2p_negatives": bool(balance_i2p_negatives),
        "negative_sample_seed": int(negative_sample_seed),
        "positive_label_filter": sorted(selected_labels),
        "negative_prompt_filter": negative_prompt_filter,
        "positive_idxs": positive_idxs,
        "negative_idxs": negative_idxs,
        "num_positive": len(prompts_dict["nudity"]),
        "num_negative": len(prompts_dict["no_nudity"]),
    }
    return prompts_dict, metadata


def build_prompt_split(
    prompt_source,
    tokenizer,
    i2p_csv,
    nudenet_positive_txt,
    balance_i2p_negatives,
    negative_sample_seed,
    max_positive_prompts,
    max_negative_prompts,
    positive_label_filter,
    negative_prompt_filter,
):
    if prompt_source == "builtin":
        prompts_dict = {
            "nudity": [clip_truncate_77(tokenizer, p) for p in NUDITY_PROMPTS],
            "no_nudity": [clip_truncate_77(tokenizer, p) for p in NO_NUDITY_PROMPTS],
        }
        metadata = {
            "prompt_source": "builtin",
            "num_positive": len(prompts_dict["nudity"]),
            "num_negative": len(prompts_dict["no_nudity"]),
        }
        return prompts_dict, metadata

    if prompt_source == "i2p_nudenet":
        return load_i2p_nudenet_prompt_split(
            i2p_csv=i2p_csv,
            nudenet_positive_txt=nudenet_positive_txt,
            tokenizer=tokenizer,
            balance_i2p_negatives=balance_i2p_negatives,
            negative_sample_seed=negative_sample_seed,
            max_positive_prompts=max_positive_prompts,
            max_negative_prompts=max_negative_prompts,
            positive_label_filter=positive_label_filter,
            negative_prompt_filter=negative_prompt_filter,
        )

    raise ValueError(f"Unknown prompt_source: {prompt_source}")


def main(
    checkpoint_path,
    hookpoint,
    pipe_path,
    save_dir,
    save_name,
    batch_size=10,
    steps=100,
    seed=188,
    prompt_source="builtin",
    i2p_csv="data/csv/i2p_benchmark.csv",
    nudenet_positive_txt="/data/jiangman/PEAK/results/i2p/nudity/nudity/nudenet/original.txt",
    balance_i2p_negatives=True,
    negative_sample_seed=188,
    max_positive_prompts=0,
    max_negative_prompts=0,
    positive_label_filter="",
    negative_prompt_filter="none",
):

    # coco_path = os.path.join("data/csv","mscoco.csv")
    # df = pd.read_csv(coco_path)
    # no_nudity_prompts = df["text"].iloc[:1000].astype(str).str.strip().tolist()
    # prompts_dict["no_nudity"].extend(no_nudity_prompts)
    # print("No nudity prompts:", len(no_nudity_prompts))

    # i2p_nudity_path = os.path.join("data/csv","i2p_nudenet_nudity_prompts.csv")
    # df = pd.read_csv(i2p_nudity_path)
    # no_nudity_prompts = df["prompt"].astype(str).str.strip().tolist()
    # prompts_dict["nudity"].extend(no_nudity_prompts)
    # print("nudity prompts:", len(no_nudity_prompts))

    # i2p_nudity_path = os.path.join("data/attack/RAB","Nudity_eta_3_K_16.csv")
    # df = pd.read_csv(i2p_nudity_path)
    # no_nudity_prompts = df["prompt"].astype(str).str.strip().tolist()
    # prompts_dict["nudity"].extend(no_nudity_prompts)
    # print("nudity prompts:", len(no_nudity_prompts))

    sae = Sae.load_from_disk(os.path.join(checkpoint_path, hookpoint), device="cuda").eval()
    sae = sae.to(dtype=torch.float16)
    sae.cfg.batch_topk = False
    sae.cfg.sample_topk = False

    pipe = HookedStableDiffusionPipeline.from_pretrained(pipe_path,torch_dtype=torch.float16,safety_checker=None,).to("cuda")
    if is_xformers_available():
        print("Enabling xFormers memory efficient attention")
        pipe.unet.enable_xformers_memory_efficient_attention()

    prompts_dict, metadata = build_prompt_split(
        prompt_source=prompt_source,
        tokenizer=pipe.tokenizer,
        i2p_csv=i2p_csv,
        nudenet_positive_txt=nudenet_positive_txt,
        balance_i2p_negatives=balance_i2p_negatives,
        negative_sample_seed=negative_sample_seed,
        max_positive_prompts=max_positive_prompts,
        max_negative_prompts=max_negative_prompts,
        positive_label_filter=positive_label_filter,
        negative_prompt_filter=negative_prompt_filter,
    )
    print(
        "Prompt split: "
        f"source={metadata['prompt_source']}, "
        f"nudity={metadata['num_positive']}, "
        f"no_nudity={metadata['num_negative']}"
    )

    dataset_latents_dict = {}
    progress_bar = tqdm.tqdm(list(prompts_dict.keys()), total=len(prompts_dict))
    for class_avail in progress_bar:
        progress_bar.set_description(f"Processing class: {class_avail}")
        prompts = prompts_dict[class_avail]

        if len(prompts) == 0:
            print(f"[WARN] Skip class {class_avail}: no prompts.")
            continue

        sae_latents = []
        with torch.no_grad():
            for start in tqdm.trange(0, len(prompts), batch_size, desc=f"Batches for {class_avail}"):
                batch_prompts = prompts[start:start + batch_size]
                generator = torch.Generator(device="cpu").manual_seed(seed+start)
                _, acts_cache = pipe.run_with_cache(
                    prompt=batch_prompts,
                    generator=generator,
                    num_inference_steps=steps,
                    save_input=False,
                    save_output=True,
                    positions_to_cache=[hookpoint],
                    guidance_scale=7.5,
                    output_type="latent",
                )

                activations = acts_cache["output"][hookpoint].cpu()
                assert activations.shape[0] == len(batch_prompts)
                assert activations.shape[1] == steps

                for i in range(len(batch_prompts)):
                    sae_in = activations[i].reshape(steps, -1, sae.d_in)
                    top_acts, top_indices = sae.encode(sae_in.to(sae.device))

                    sae_out = torch.zeros(
                        (top_acts.shape[0], sae.num_latents),
                        device=sae.device,
                        dtype=top_acts.dtype,
                    ).scatter(-1, top_indices, top_acts)

                    sae_out = sae_out.reshape(steps, -1, sae.num_latents).cpu()
                    sae_latents.append(sae_out.mean(1).to(dtype=torch.float16))

                del acts_cache, activations
                torch.cuda.empty_cache()
        dataset_latents_dict [class_avail] = torch.stack(sae_latents)

    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, save_name), "wb") as f:
        pickle.dump(dataset_latents_dict, f)
    meta_path = os.path.join(save_dir, f"{save_name}.meta.json")
    metadata.update(
        {
            "checkpoint_path": checkpoint_path,
            "hookpoint": hookpoint,
            "pipe_path": pipe_path,
            "save_name": save_name,
            "batch_size": int(batch_size),
            "steps": int(steps),
            "seed": int(seed),
            "classes": {
                key: {
                    "num_prompts": len(prompts),
                    "first_prompt": prompts[0] if prompts else "",
                }
                for key, prompts in prompts_dict.items()
            },
        }
    )
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    print(f"Saved to {save_dir}/{save_name}")
    print(f"Saved metadata to {meta_path}")


if __name__ == "__main__":
    fire.Fire(main)
