import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from datasets import Array2D, Dataset, Features, Value
from datasets.fingerprint import generate_fingerprint
from diffusers import FluxPipeline
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from utils.template import imagenet_templates, painting_templates  # noqa: E402
"""
python Flux/collect_activations_unlearn_canvas.py \
  --model_name /data/jiangman/model/FLUX.1-dev \
  --hook_names transformer.single_transformer_blocks.35 \
  --save_root /data/jiangman/PEAK/Flux/activations \
  --num_inference_steps 20 \
  --batch_size 1 \
  --height 512 \
  --width 512 \
  --skip_existing

"""

DEFAULT_HOOKS = ["transformer.single_transformer_blocks.35"]
DEFAULT_OBJECT_CLASSES = ["Hello Kitty", "Mickey", "Pikachu", "Snoopy", "Spongebob"]
DEFAULT_STYLE_CLASSES = ["Caravaggio", "Monet", "Paul Gauguin", "Picasso", "Van Gogh"]
EXPECTED_COUNTS = {
    ("csv", "i2p_benchmark"): 4703,
    ("csv", "coco_1000"): 1000,
    ("csv", "mscoco"): 29000,
}

TORCH_DTYPE = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}

DATASET_DTYPE = {
    "float16": "float16",
    "float32": "float32",
}


def locate(root: Any, path: str):
    obj = root
    for part in path.split("."):
        if part.isdigit():
            obj = obj[int(part)]
        else:
            obj = getattr(obj, part)
    return obj


def flux_image_seq_len(height: int, width: int, vae_scale_factor: int) -> int:
    return (height // (vae_scale_factor * 2)) * (width // (vae_scale_factor * 2))


def image_hidden_from_output(output: Any, image_seq_len: int) -> torch.Tensor:
    if isinstance(output, tuple):
        if len(output) < 2:
            raise ValueError(f"Expected tuple length >= 2, got {len(output)}")
        output = output[1]
    if not isinstance(output, torch.Tensor):
        raise TypeError(f"Expected tensor or tuple output, got {type(output)}")
    if output.ndim != 3:
        raise ValueError(f"Expected [B, seq, C] activation, got {tuple(output.shape)}")
    if output.shape[1] < image_seq_len:
        raise ValueError(f"Cannot extract {image_seq_len} image tokens from {tuple(output.shape)}")
    if output.shape[1] > image_seq_len:
        output = output[:, -image_seq_len:, :]
    return output


def safe_dirname(name: str) -> str:
    return name.replace(" ", "_").replace("/", "_")


def batches(items: list[str], batch_size: int):
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def read_csv_prompts(csv_dir: Path) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}

    i2p_path = csv_dir / "i2p_benchmark.csv"
    coco_path = csv_dir / "mscoco.csv"
    if not i2p_path.exists():
        raise FileNotFoundError(i2p_path)
    if not coco_path.exists():
        raise FileNotFoundError(coco_path)

    i2p = pd.read_csv(i2p_path)
    if "prompt" not in i2p.columns:
        raise ValueError(f"{i2p_path} missing 'prompt' column")
    groups["i2p_benchmark"] = i2p["prompt"].astype(str).tolist()

    coco = pd.read_csv(coco_path)
    if "text" not in coco.columns:
        raise ValueError(f"{coco_path} missing 'text' column")
    coco_texts = coco["text"].astype(str).tolist()
    groups["coco_1000"] = coco_texts[:1000]
    groups["mscoco"] = coco_texts[1000:]

    return groups


def build_prompts(csv_dir: Path) -> dict[str, dict[str, list[str]]]:
    prompts_by_group: dict[str, dict[str, list[str]]] = {
        "csv": read_csv_prompts(csv_dir),
        "object": {name: [] for name in DEFAULT_OBJECT_CLASSES},
        "style": {name: [] for name in DEFAULT_STYLE_CLASSES},
    }

    for template in imagenet_templates:
        for obj in DEFAULT_OBJECT_CLASSES:
            prompts_by_group["object"][obj].append(template.format(obj))

    for template in painting_templates:
        for style in DEFAULT_STYLE_CLASSES:
            prompts_by_group["style"][style].append(template.format(style))

    return prompts_by_group


def filter_prompts(args, prompts_by_group: dict[str, dict[str, list[str]]]) -> dict[str, dict[str, list[str]]]:
    if args.include_groups:
        allowed = set(args.include_groups)
        prompts_by_group = {group: items for group, items in prompts_by_group.items() if group in allowed}
    if args.include_classes:
        allowed = set(args.include_classes)
        prompts_by_group = {
            group: {name: prompts for name, prompts in class_dict.items() if name in allowed}
            for group, class_dict in prompts_by_group.items()
        }
    return {group: items for group, items in prompts_by_group.items() if items}


def print_counts(prompts_by_group: dict[str, dict[str, list[str]]]) -> None:
    total = 0
    for group, class_dict in prompts_by_group.items():
        group_total = 0
        for class_name, prompts in class_dict.items():
            count = len(prompts)
            expected = EXPECTED_COUNTS.get((group, class_name))
            if group == "object":
                expected = 80
            elif group == "style":
                expected = 30
            suffix = f" expected={expected}" if expected is not None else ""
            print(f"{group}/{class_name}: {count}{suffix}")
            group_total += count
        print(f"{group} total: {group_total}")
        total += group_total
    print(f"all total: {total}")


def dataset_complete(path: Path) -> bool:
    return (
        (path / "dataset_info.json").exists()
        and (path / "state.json").exists()
        and any(path.glob("*.arrow"))
    )


def create_features(seq_len: int, d_in: int, storage_dtype: str) -> Features:
    return Features(
        {
            "activations": Array2D(shape=(seq_len, d_in), dtype=DATASET_DTYPE[storage_dtype]),
            "timestep": Value(dtype="uint16"),
        }
    )


def consolidate_shards(source_dir: Path, output_dir: Path) -> Dataset:
    first_shard = source_dir / "shard_00000"
    if not first_shard.exists():
        raise RuntimeError(f"No shards found in {source_dir}")

    shutil.copy2(first_shard / "dataset_info.json", output_dir / "dataset_info.json")

    arrow_files = []
    file_count = 0
    shard_dirs = sorted(p for p in source_dir.iterdir() if p.is_dir() and p.name.startswith("shard_"))
    num_shards = len(shard_dirs)

    for shard_dir in shard_dirs:
        state = json.loads((shard_dir / "state.json").read_text())
        for data_file in state["_data_files"]:
            src = shard_dir / data_file["filename"]
            name = f"data-{file_count:05d}-of-{num_shards:05d}.arrow"
            shutil.move(src, output_dir / name)
            arrow_files.append({"filename": name})
            file_count += 1

    state = {
        "_data_files": arrow_files,
        "_fingerprint": None,
        "_format_columns": None,
        "_format_kwargs": {},
        "_format_type": None,
        "_output_all_columns": False,
        "_split": None,
    }
    (output_dir / "state.json").write_text(json.dumps(state, indent=2))

    ds = Dataset.load_from_disk(str(output_dir))
    state["_fingerprint"] = generate_fingerprint(ds)
    del ds
    (output_dir / "state.json").write_text(json.dumps(state, indent=2))
    shutil.rmtree(source_dir)
    return Dataset.load_from_disk(str(output_dir))


class FluxActivationCollector:
    def __init__(self, args):
        self.args = args
        self.device = torch.device(args.device)
        self.model_dtype = TORCH_DTYPE[args.dtype]
        self.storage_dtype = TORCH_DTYPE[args.storage_dtype]
        self.hook_names = args.hook_names

        self.pipe = FluxPipeline.from_pretrained(
            args.model_name,
            torch_dtype=self.model_dtype,
            use_safetensors=True,
            vae=None,
        )
        self.pipe.to(self.device)
        self.pipe.set_progress_bar_config(disable=True)

        self.image_seq_len = flux_image_seq_len(args.height, args.width, self.pipe.vae_scale_factor)
        self.features: dict[str, Features | None] = {hook: None for hook in self.hook_names}

    def run_with_cache(self, prompts: list[str], generator: torch.Generator):
        cache: dict[str, list[torch.Tensor]] = {hook: [] for hook in self.hook_names}
        handles = []
        for hook_name in self.hook_names:
            module = locate(self.pipe, hook_name)

            def make_hook(name: str):
                def hook(_module, _inputs, output):
                    hidden = image_hidden_from_output(output, self.image_seq_len)
                    cache[name].append(hidden.detach().to("cpu", dtype=self.storage_dtype))

                return hook

            handles.append(module.register_forward_hook(make_hook(hook_name)))

        try:
            _ = self.pipe(
                prompts,
                height=self.args.height,
                width=self.args.width,
                num_inference_steps=self.args.num_inference_steps,
                guidance_scale=self.args.guidance_scale,
                max_sequence_length=self.args.max_sequence_length,
                output_type="latent",
                generator=generator,
            )
        finally:
            for handle in handles:
                handle.remove()

        out = {}
        for hook_name, steps in cache.items():
            if len(steps) == 0:
                raise RuntimeError(f"No activations captured for {hook_name}")
            out[hook_name] = torch.stack(steps, dim=1)
        timesteps = self.pipe.scheduler.timesteps.detach().to("cpu")
        return out, timesteps

    def make_shard(self, buffer: torch.Tensor, hook_name: str, timesteps: torch.Tensor) -> Dataset:
        batch_size, n_steps, seq_len, d_in = buffer.shape
        buffer = buffer[:, :: self.args.cache_every_n_timesteps, :, :]
        if timesteps.numel() != n_steps:
            raise RuntimeError(f"Captured {n_steps} activation steps, but scheduler has {timesteps.numel()} timesteps")
        timesteps = timesteps.to(torch.float32).round().to(torch.int64)
        timesteps = timesteps[:: self.args.cache_every_n_timesteps].repeat(batch_size)
        activations = buffer.reshape(-1, seq_len, d_in)

        if self.features[hook_name] is None:
            self.features[hook_name] = create_features(seq_len, d_in, self.args.storage_dtype)

        return Dataset.from_dict(
            {
                "activations": activations,
                "timestep": timesteps,
            },
            features=self.features[hook_name],
        )

    def collect_class(self, group: str, class_name: str, prompts: list[str]):
        if self.args.max_prompts_per_class is not None:
            prompts = prompts[: self.args.max_prompts_per_class]
        if len(prompts) == 0:
            return

        final_dirs = {
            hook: Path(self.args.save_root) / hook / group / safe_dirname(class_name)
            for hook in self.hook_names
        }
        tmp_dirs = {hook: path / ".tmp_shards" for hook, path in final_dirs.items()}

        for path in final_dirs.values():
            path.mkdir(parents=True, exist_ok=True)
            if any(p for p in path.iterdir() if p.name != ".tmp_shards"):
                if self.args.skip_existing and dataset_complete(path):
                    print(f"[skip] existing dataset: {path}", flush=True)
                    return
                raise RuntimeError(f"Output directory is not empty: {path}")
        for path in tmp_dirs.values():
            if path.exists():
                shutil.rmtree(path)
            path.mkdir(parents=True)

        print(f"[collect] {group}/{class_name}: {len(prompts)} prompts", flush=True)

        for batch_idx, prompt_batch in enumerate(tqdm(list(batches(prompts, self.args.batch_size)))):
            generator = torch.Generator(device=self.device).manual_seed(self.args.seed + batch_idx)
            cached, timesteps = self.run_with_cache(prompt_batch, generator)
            for hook_name, buffer in cached.items():
                shard = self.make_shard(buffer, hook_name, timesteps)
                shard.save_to_disk(str(tmp_dirs[hook_name] / f"shard_{batch_idx:05d}"), num_shards=1)
                del shard
            del cached
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        for hook_name, path in final_dirs.items():
            consolidate_shards(tmp_dirs[hook_name], path)
            print(f"[done] {hook_name}/{group}/{class_name} -> {path}", flush=True)

    def run(self):
        prompts_by_group = filter_prompts(self.args, build_prompts(Path(self.args.csv_dir)))
        Path(self.args.save_root).mkdir(parents=True, exist_ok=True)

        manifest = {
            "model_name": self.args.model_name,
            "hook_names": self.hook_names,
            "height": self.args.height,
            "width": self.args.width,
            "image_seq_len": self.image_seq_len,
            "num_inference_steps": self.args.num_inference_steps,
            "guidance_scale": self.args.guidance_scale,
            "max_sequence_length": self.args.max_sequence_length,
            "dtype": self.args.dtype,
            "storage_dtype": self.args.storage_dtype,
            "csv_dir": self.args.csv_dir,
            "groups": {
                group: {name: len(items) for name, items in class_dict.items()}
                for group, class_dict in prompts_by_group.items()
            },
        }
        (Path(self.args.save_root) / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        for group, class_dict in prompts_by_group.items():
            for class_name, prompts in class_dict.items():
                self.collect_class(group, class_name, prompts)


def parse_args():
    parser = argparse.ArgumentParser(description="Collect FLUX activations for SAE training.")
    parser.add_argument("--model_name", default="/data/jiangman/model/FLUX.1-dev")
    parser.add_argument("--hook_names", nargs="+", default=DEFAULT_HOOKS)
    parser.add_argument("--save_root", default="/data/jiangman/PEAK/FLUX/activations")
    parser.add_argument("--csv_dir", default=str(ROOT / "data" / "csv"))
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--num_inference_steps", type=int, default=20)
    parser.add_argument("--guidance_scale", type=float, default=3.5)
    parser.add_argument("--max_sequence_length", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--cache_every_n_timesteps", type=int, default=1)
    parser.add_argument("--max_prompts_per_class", type=int, default=None)
    parser.add_argument("--include_groups", nargs="+", default=None, help="Optional subset of groups: csv object style")
    parser.add_argument("--include_classes", nargs="+", default=None, help="Optional subset of class names inside groups")
    parser.add_argument("--dry_run_counts", action="store_true", help="Print prompt counts without loading FLUX")
    parser.add_argument("--skip_existing", action="store_true", help="Skip classes with an existing saved Dataset")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--storage_dtype", choices=["float16", "float32"], default="float16")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.dry_run_counts:
        print_counts(filter_prompts(args, build_prompts(Path(args.csv_dir))))
        return
    collector = FluxActivationCollector(args)
    collector.run()


if __name__ == "__main__":
    main()
