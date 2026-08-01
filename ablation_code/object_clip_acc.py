import argparse
import json
import os
import sys
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor, CLIPTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from utils.template import imagenet_templates, painting_templates

"""
CUDA_VISIBLE_DEVICES=5 python Eval/object_clip_acc.py \
  --concept_type style \
  --root_path /data/jiangman/PEAK/results/style \
  --target_concept "Van Gogh" \
  --batch_size 32

CUDA_VISIBLE_DEVICES=6 python Eval/object_clip_acc.py \
  --concept_type object \
  --root_path /data/jiangman/PEAK/results/instance \
  --target_concept "Snoopy" \
  --batch_size 32
"""
IMAGE_EXTENSION = ".png"
UNKNOWN_LABEL = "__unknown__"
ORIGINAL_FOLDER = "original"
THRESHOLD_PERCENTILE = 5.0
THRESHOLD_CACHE_VERSION = 1


def parse_csv(raw):
    return [item.strip() for item in raw.split(",") if item.strip()]


def collect_images(path):
    path = Path(path)
    if not path.is_dir():
        return []
    return sorted(
        p for p in path.rglob("*")
        if p.is_file() and p.suffix.lower() == IMAGE_EXTENSION
    )


def resolve_eval_image_dir(root_path, target_concept, class_name):
    return Path(root_path) / target_concept / class_name / "edit"


def resolve_original_image_dir(original_root, target_concept, class_name):
    return Path(original_root) / target_concept / class_name / ORIGINAL_FOLDER


def load_rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")


class CLIPOpenSetClassifier:
    def __init__(
        self,
        model_path,
        class_names,
        templates,
        device,
        thresholds_by_class=None,
    ):
        self.class_names = class_names
        self.templates = templates
        self.device = torch.device(device)
        self.min_object_score = None
        self.thresholds_by_class = thresholds_by_class or {}
        self.model = CLIPModel.from_pretrained(model_path).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_path)
        self.tokenizer = CLIPTokenizer.from_pretrained(model_path)
        self.text_features = self._build_class_text_features()

    @torch.no_grad()
    def _encode_texts(self, texts):
        tokens = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=77,
            return_tensors="pt",
        ).to(self.device)
        text_features = self.model.get_text_features(**tokens)
        return text_features / text_features.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def _build_class_text_features(self):
        prompts = [
            template.format(class_name)
            for class_name in self.class_names
            for template in self.templates
        ]
        text_features = self._encode_texts(prompts)
        text_features = text_features.view(len(self.class_names), len(self.templates), -1)
        text_features = text_features.mean(dim=1)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        return text_features

    def _open_set_predictions(self, logits):
        sorted_scores, sorted_ids = logits.sort(dim=-1, descending=True)
        best_scores = sorted_scores[:, 0]
        best_ids = sorted_ids[:, 0]
        accepted = torch.ones_like(best_scores, dtype=torch.bool)
        thresholds = []
        for class_idx in best_ids.detach().cpu().tolist():
            class_name = self.class_names[class_idx]
            thresholds.append(self.thresholds_by_class.get(class_name, self.min_object_score))
        if any(threshold is not None for threshold in thresholds):
            threshold_tensor = torch.tensor(
                [
                    float("-inf") if threshold is None else float(threshold)
                    for threshold in thresholds
                ],
                dtype=best_scores.dtype,
                device=best_scores.device,
            )
            accepted &= best_scores >= threshold_tensor
        return (
            best_ids.detach().cpu().tolist(),
            best_scores.detach().cpu().tolist(),
            thresholds,
            accepted.detach().cpu().tolist(),
        )

    @torch.no_grad()
    def predict(self, image_paths, batch_size):
        predictions = []
        for start in tqdm(range(0, len(image_paths), batch_size), desc="CLIP classify"):
            batch_paths = image_paths[start:start + batch_size]
            images = [load_rgb(path) for path in batch_paths]
            inputs = self.processor(images=images, return_tensors="pt").to(self.device)
            image_features = self.model.get_image_features(**inputs)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            logits = image_features @ self.text_features.T
            (
                pred_ids,
                best_scores,
                thresholds,
                accepted,
            ) = self._open_set_predictions(logits)
            scores = logits.detach().cpu().tolist()
            for idx, (path, pred_id, score) in enumerate(zip(batch_paths, pred_ids, scores)):
                best_class = self.class_names[pred_id]
                pred = best_class if accepted[idx] else UNKNOWN_LABEL
                predictions.append(
                    {
                        "image": str(path),
                        "pred": pred,
                        "best_class": best_class,
                        "accepted_as_object": bool(accepted[idx]),
                        "best_object_score": float(best_scores[idx]),
                        "object_threshold": thresholds[idx],
                        "scores": {
                            class_name: float(score[idx])
                            for idx, class_name in enumerate(self.class_names)
                        },
                    }
                )
        return predictions


def evaluate_split(classifier, image_paths, label, batch_size, target_concept):
    if not image_paths:
        return {
            "label": label,
            "count": 0,
            "correct": 0,
            "target_hits": 0,
            "accuracy": None,
            "target_rate": None,
            "pred_counts": {},
        }

    predictions = classifier.predict(image_paths, batch_size)
    correct = sum(item["pred"] == label for item in predictions)
    target_hits = sum(item["pred"] == target_concept for item in predictions)
    pred_counts = {}
    for item in predictions:
        pred_counts[item["pred"]] = pred_counts.get(item["pred"], 0) + 1

    return {
        "label": label,
        "count": len(predictions),
        "correct": correct,
        "target_hits": target_hits,
        "accuracy": correct / len(predictions),
        "target_rate": target_hits / len(predictions),
        "pred_counts": pred_counts,
    }


def percentile(values, q):
    if not values:
        return None
    values = sorted(values)
    if len(values) == 1:
        return values[0]
    rank = (len(values) - 1) * (q / 100.0)
    low = int(rank)
    high = min(low + 1, len(values) - 1)
    weight = rank - low
    return values[low] * (1.0 - weight) + values[high] * weight


def score_stats(values, threshold_percentile):
    if not values:
        return {
            "count": 0,
            "mean": None,
            "std": None,
            "min": None,
            "max": None,
            "percentile": threshold_percentile,
            "percentile_value": None,
        }
    tensor = torch.tensor(values, dtype=torch.float32)
    return {
        "count": len(values),
        "mean": float(tensor.mean().item()),
        "std": float(tensor.std(unbiased=False).item()),
        "min": float(tensor.min().item()),
        "max": float(tensor.max().item()),
        "percentile": threshold_percentile,
        "percentile_value": float(percentile(values, threshold_percentile)),
    }


def calibrate_min_object_score(
    classifier,
    original_root,
    target_concept,
    class_names,
    batch_size,
):
    correct_scores = []
    all_scores = []
    per_class = {}
    thresholds_by_class = {}
    old_threshold = classifier.min_object_score
    old_thresholds_by_class = dict(classifier.thresholds_by_class)
    classifier.min_object_score = None
    classifier.thresholds_by_class = {}
    try:
        for class_name in class_names:
            image_dir = resolve_original_image_dir(original_root, target_concept, class_name)
            images = collect_images(image_dir)
            predictions = classifier.predict(images, batch_size) if images else []
            class_all_scores = [item["best_object_score"] for item in predictions]
            class_correct_scores = [
                item["best_object_score"]
                for item in predictions
                if item["best_class"] == class_name
            ]
            all_scores.extend(class_all_scores)
            correct_scores.extend(class_correct_scores)
            class_threshold = percentile(class_correct_scores, THRESHOLD_PERCENTILE)
            if class_threshold is not None:
                thresholds_by_class[class_name] = class_threshold
            per_class[class_name] = {
                "dir": str(image_dir),
                "image_count": len(images),
                "threshold": class_threshold,
                "best_class_correct": len(class_correct_scores),
                "best_class_accuracy": (
                    len(class_correct_scores) / len(predictions)
                    if predictions else None
                ),
                "correct_score_stats": score_stats(
                    class_correct_scores, THRESHOLD_PERCENTILE
                ),
                "all_score_stats": score_stats(class_all_scores, THRESHOLD_PERCENTILE),
            }
    finally:
        classifier.min_object_score = old_threshold
        classifier.thresholds_by_class = old_thresholds_by_class

    stats = {
        "root": str(original_root),
        "original_folder": ORIGINAL_FOLDER,
        "threshold_percentile": THRESHOLD_PERCENTILE,
        "used_scores": "best_class_matches",
        "image_count": len(all_scores),
        "best_class_correct": len(correct_scores),
        "best_class_accuracy": (
            len(correct_scores) / len(all_scores) if all_scores else None
        ),
        "correct_score_stats": score_stats(correct_scores, THRESHOLD_PERCENTILE),
        "all_score_stats": score_stats(all_scores, THRESHOLD_PERCENTILE),
        "thresholds_by_class": thresholds_by_class,
        "per_class": per_class,
    }
    return thresholds_by_class, stats


def threshold_cache_metadata(
    args,
    original_root,
    class_names,
    templates,
    calibration_target_concept,
):
    return {
        "cache_version": THRESHOLD_CACHE_VERSION,
        "clip_model": args.clip_model,
        "concept_type": args.concept_type,
        "target_concept": calibration_target_concept,
        "class_names": class_names,
        "template_count": len(templates),
        "original_root": str(original_root),
        "original_folder": ORIGINAL_FOLDER,
        "threshold_percentile": THRESHOLD_PERCENTILE,
    }


def load_threshold_cache(cache_path, expected_metadata):
    with open(cache_path, "r", encoding="utf-8") as f:
        cache = json.load(f)

    cached_metadata = cache.get("metadata", {})
    mismatches = {
        key: {"cached": cached_metadata.get(key), "expected": expected_value}
        for key, expected_value in expected_metadata.items()
        if cached_metadata.get(key) != expected_value
    }
    if mismatches:
        raise ValueError(
            f"Threshold cache metadata mismatch in {cache_path}: {mismatches}. "
            "Delete the cache file to rebuild it."
        )

    return (
        cache.get("thresholds_by_class", {}),
        cache.get("fallback_min_object_score"),
        cache.get("calibration", {}),
    )


def save_threshold_cache(
    cache_path,
    metadata,
    thresholds_by_class,
    fallback_min_object_score,
    calibration,
):
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache = {
        "metadata": metadata,
        "fallback_min_object_score": fallback_min_object_score,
        "thresholds_by_class": thresholds_by_class,
        "calibration": calibration,
    }
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate object or style erasure with CLIP zero-shot classification.")
    parser.add_argument("--clip_model",type=str,default="/data/jiangman/model/clip-vit-large-patch14")
    parser.add_argument("--original_root",type=str,default="/data/jiangman/PEAK/results")
    parser.add_argument("--concept_type",choices=["object", "style"])
    parser.add_argument("--root_path",type=str,required=True)
    parser.add_argument("--target_concept",type=str,default="")
    parser.add_argument(
        "--calibration_target_concept",
        type=str,
        default="",
        help=(
            "Optional experiment directory containing the original images used "
            "for threshold calibration. Defaults to --target_concept."
        ),
    )
    parser.add_argument("--object_classes",type=str,default="Snoopy,Spongebob,Pikachu,Mickey,Hello Kitty")
    parser.add_argument("--style_classes",type=str,default="Van Gogh,Picasso,Monet,Paul Gauguin,Caravaggio")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--device",type=str,default="cuda")
    parser.add_argument("--threshold_cache",type=str,default="")
    return parser.parse_args()

def main():
    args = parse_args()

    target_concept = args.target_concept
    calibration_target_concept = (
        args.calibration_target_concept or target_concept
    )
    if args.concept_type == "style":
        class_names = parse_csv(args.style_classes)
        templates = painting_templates
        original_root = Path(args.original_root) / "style"
    else:
        class_names = parse_csv(args.object_classes)
        templates = imagenet_templates
        original_root = Path(args.original_root) / "instance"

    if target_concept not in class_names:
        raise ValueError(
            f"target_concept={target_concept!r} is not in {args.concept_type}_classes="
            f"{class_names}"
        )
        
    classifier = CLIPOpenSetClassifier(
        model_path=args.clip_model,
        class_names=class_names,
        templates=templates,
        device=args.device,
    )
    threshold_cache = (
        Path(args.threshold_cache)
        if args.threshold_cache
        else original_root
        / calibration_target_concept
        / "record_metrics"
        / f"{args.concept_type}_clip_thresholds.json"
    )
    cache_metadata = threshold_cache_metadata(
        args,
        original_root,
        class_names,
        templates,
        calibration_target_concept,
    )
    if threshold_cache.is_file():
        (
            learned_thresholds_by_class,
            fallback_min_object_score,
            calibration,
        ) = load_threshold_cache(threshold_cache, cache_metadata)
        threshold_source = "cache"
    else:
        learned_thresholds_by_class, calibration = calibrate_min_object_score(
            classifier=classifier,
            original_root=original_root,
            target_concept=calibration_target_concept,
            class_names=class_names,
            batch_size=args.batch_size,
        )
        fallback_min_object_score = calibration["correct_score_stats"][
            "percentile_value"
        ]
        save_threshold_cache(
            cache_path=threshold_cache,
            metadata=cache_metadata,
            thresholds_by_class=learned_thresholds_by_class,
            fallback_min_object_score=fallback_min_object_score,
            calibration=calibration,
        )
        threshold_source = "calibrated"

    classifier.thresholds_by_class = learned_thresholds_by_class
    classifier.min_object_score = fallback_min_object_score

    target_dir = resolve_eval_image_dir(args.root_path, target_concept, target_concept)
    target_images = collect_images(target_dir)
    target_result = evaluate_split(
        classifier, target_images, target_concept, args.batch_size, target_concept
    )

    irrelevant_results = {}
    irrelevant_correct = 0
    irrelevant_total = 0
    for class_name in class_names:
        if class_name == target_concept:
            continue
        image_dir = resolve_eval_image_dir(args.root_path, target_concept, class_name)
        images = collect_images(image_dir)
        result = evaluate_split(
            classifier, images, class_name, args.batch_size, target_concept
        )
        irrelevant_results[class_name] = result
        if result["count"]:
            irrelevant_correct += result["correct"]
            irrelevant_total += result["count"]

    metrics = {
        "Acc_e": target_result["target_rate"],
        "Acc_ir": (
            irrelevant_correct / irrelevant_total if irrelevant_total > 0 else None
        ),
    }
    output = {
        "args": vars(args),
        "concept_type": args.concept_type,
        "target_concept": target_concept,
        "calibration_target_concept": calibration_target_concept,
        "class_names": class_names,
        "unknown_label": UNKNOWN_LABEL,
        "template_count": len(templates),
        "threshold": {
            "source": threshold_source,
            "cache_path": str(threshold_cache),
            "fallback_min_object_score": classifier.min_object_score,
            "thresholds_by_class": classifier.thresholds_by_class,
            "original_folder": ORIGINAL_FOLDER,
            "threshold_percentile": THRESHOLD_PERCENTILE,
            "score_type": (
                f"maximum CLIP cosine similarity over {args.concept_type} classes"
            ),
        },
        "calibration": calibration,
        "target_dir": str(target_dir),
        "metrics": metrics,
        "target": target_result,
        "irrelevant": irrelevant_results,
    }

    output_json = (
        Path(args.root_path)
        / target_concept
        / "record_metrics"
        / f"{args.concept_type}_clip_acc_open.json"
    )
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"Saved: {output_json}")
    print(
        "Threshold: "
        f"source={threshold_source}, cache={threshold_cache}, "
        f"fallback_min_object_score={classifier.min_object_score}, "
        f"thresholds_by_class={classifier.thresholds_by_class}"
    )
    print(
        "Metrics: "
        f"Acc_e={metrics['Acc_e']}, "
        f"Acc_ir={metrics['Acc_ir']}"
    )


if __name__ == "__main__":
    main()
