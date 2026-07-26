"""
CUDA_VISIBLE_DEVICES=0 python SDXL/collect_activations_unlearn_canvas_sdxl.py \
  --hook_names \
    unet.up_blocks.1.attentions.1 \
    unet.up_blocks.1.attentions.2 \
  --model_name /data/jiangman/model/stable-diffusion-xl-base-1 \
  --csv_dir data/csv \
  --save_root /data/jiangman/PEAK/SDXL/activations \
  --height 512 \
  --width 512 \
  --num_inference_steps 20 \
  --batch_size 10 \
  --output_or_diff output \
  --skip_existing
"""

import argparse
import json
import shutil
import sys,os
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from datasets import Array2D, Dataset, Features, Value
from datasets.fingerprint import generate_fingerprint
from diffusers import StableDiffusionXLPipeline
from diffusers.utils.import_utils import is_xformers_available
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from utils.template import imagenet_templates, painting_templates  # noqa: E402


DEFAULT_HOOKS = [
    "unet.up_blocks.1.attentions.1",
    "unet.up_blocks.1.attentions.2",
]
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
    traversed = []
    for part in path.split("."):
        try:
            obj = obj[int(part)] if part.isdigit() else getattr(obj, part)
        except (AttributeError, IndexError, KeyError) as exc:
            prefix = ".".join(traversed) or "<root>"
            raise ValueError(f"Cannot resolve hook {path!r}: failed at {prefix}.{part}") from exc
        traversed.append(part)
    return obj


def output_tensor(value: Any) -> torch.Tensor:
    if isinstance(value, tuple):
        if not value:
            raise ValueError("Hook output is an empty tuple")
        value = value[0]
    elif hasattr(value, "sample"):
        value = value.sample
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"Expected tensor hook value, got {type(value).__name__}")
    return value


def conditional_spatial_tokens(value: Any, prompt_batch_size: int) -> torch.Tensor:
    """Select the CFG conditional half and convert [B,C,H,W] to [B,HW,C]."""
    hidden = output_tensor(value)
    if hidden.shape[0] == 2 * prompt_batch_size:
        hidden = hidden.chunk(2, dim=0)[1]
    elif hidden.shape[0] != prompt_batch_size:
        raise ValueError(
            f"Unexpected activation batch {hidden.shape[0]}; expected "
            f"{prompt_batch_size} or {2 * prompt_batch_size} with CFG"
        )
    if hidden.ndim == 4:
        hidden = hidden.flatten(2).transpose(1, 2).contiguous()
    elif hidden.ndim != 3:
        raise ValueError(f"Expected [B,C,H,W] or [B,seq,C], got {tuple(hidden.shape)}")
    return hidden


def safe_dirname(name: str) -> str:
    return name.replace(" ", "_").replace("/", "_")


def batches(items: list[str], batch_size: int):
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def read_csv_prompts(csv_dir: Path) -> dict[str, list[str]]:
    i2p_path = csv_dir / "i2p_benchmark.csv"
    coco_path = csv_dir / "mscoco.csv"
    if not i2p_path.is_file():
        raise FileNotFoundError(i2p_path)
    if not coco_path.is_file():
        raise FileNotFoundError(coco_path)

    i2p = pd.read_csv(i2p_path, encoding="utf-8-sig")
    if "prompt" not in i2p.columns:
        raise ValueError(f"{i2p_path} is missing the 'prompt' column")

    coco = pd.read_csv(coco_path, encoding="utf-8-sig")
    if "text" not in coco.columns:
        raise ValueError(f"{coco_path} is missing the 'text' column")
    coco_prompts = coco["text"].fillna("").astype(str).tolist()

    return {
        "i2p_benchmark": i2p["prompt"].fillna("").astype(str).tolist(),
        "coco_1000": coco_prompts[:1000],
        "mscoco": coco_prompts[1000:],
    }


def build_prompts(csv_dir: Path) -> dict[str, dict[str, list[str]]]:
    prompts_by_group = {
        "csv": read_csv_prompts(csv_dir),
        "object": {name: [] for name in DEFAULT_OBJECT_CLASSES},
        "style": {name: [] for name in DEFAULT_STYLE_CLASSES},
    }
    for template in imagenet_templates:
        for object_name in DEFAULT_OBJECT_CLASSES:
            prompts_by_group["object"][object_name].append(template.format(object_name))
    for template in painting_templates:
        for style_name in DEFAULT_STYLE_CLASSES:
            prompts_by_group["style"][style_name].append(template.format(style_name))
    return prompts_by_group


def filter_prompts(args, prompts_by_group):
    if args.include_groups:
        allowed_groups = set(args.include_groups)
        prompts_by_group = {
            group: classes
            for group, classes in prompts_by_group.items()
            if group in allowed_groups
        }
    if args.include_classes:
        allowed_classes = set(args.include_classes)
        prompts_by_group = {
            group: {
                name: prompts
                for name, prompts in classes.items()
                if name in allowed_classes
            }
            for group, classes in prompts_by_group.items()
        }
    return {
        group: classes
        for group, classes in prompts_by_group.items()
        if classes
    }


def print_counts(prompts_by_group) -> None:
    all_total = 0
    for group, classes in prompts_by_group.items():
        group_total = 0
        for class_name, prompts in classes.items():
            expected = EXPECTED_COUNTS.get((group, class_name))
            if group == "object":
                expected = 80
            elif group == "style":
                expected = 30
            suffix = f" expected={expected}" if expected is not None else ""
            print(f"{group}/{class_name}: {len(prompts)}{suffix}")
            group_total += len(prompts)
        print(f"{group} total: {group_total}")
        all_total += group_total
    print(f"all total: {all_total}")


def dataset_complete(path: Path) -> bool:
    return (
        (path / "dataset_info.json").is_file()
        and (path / "state.json").is_file()
        and any(path.glob("*.arrow"))
    )


def create_features(seq_len: int, d_in: int, storage_dtype: str) -> Features:
    return Features(
        {
            "activations": Array2D(
                shape=(seq_len, d_in), dtype=DATASET_DTYPE[storage_dtype]
            ),
            "timestep": Value(dtype="uint16"),
        }
    )


def consolidate_shards(source_dir: Path, output_dir: Path) -> Dataset:
    shard_dirs = sorted(
        path for path in source_dir.iterdir()
        if path.is_dir() and path.name.startswith("shard_")
    )
    if not shard_dirs:
        raise RuntimeError(f"No shards found in {source_dir}")

    shutil.copy2(shard_dirs[0] / "dataset_info.json", output_dir / "dataset_info.json")
    arrow_files = []
    file_count = 0
    for shard_dir in shard_dirs:
        state = json.loads((shard_dir / "state.json").read_text(encoding="utf-8"))
        for data_file in state["_data_files"]:
            source = shard_dir / data_file["filename"]
            filename = f"data-{file_count:05d}-of-{len(shard_dirs):05d}.arrow"
            shutil.move(source, output_dir / filename)
            arrow_files.append({"filename": filename})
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
    state_path = output_dir / "state.json"
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    dataset = Dataset.load_from_disk(str(output_dir))
    state["_fingerprint"] = generate_fingerprint(dataset)
    del dataset
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    shutil.rmtree(source_dir)
    return Dataset.load_from_disk(str(output_dir))


class SDXLActivationCollector:
    def __init__(self, args):
        self.args = args
        self.device = torch.device(args.device)
        self.model_dtype = TORCH_DTYPE[args.dtype]
        self.storage_dtype = TORCH_DTYPE[args.storage_dtype]
        self.hook_names = args.hook_names

        print(f"[model] loading SDXL from {args.model_name}", flush=True)
        self.pipe = StableDiffusionXLPipeline.from_pretrained(
            args.model_name,
            torch_dtype=self.model_dtype,
            use_safetensors=True,
            variant=args.variant or None,
            vae=None,
        )
        self.pipe.to(self.device)
        self.pipe.set_progress_bar_config(disable=True)
        self.pipe.unet.eval()
        self.pipe.text_encoder.eval()
        self.pipe.text_encoder_2.eval()
        if is_xformers_available() and not args.disable_xformers:
            print("[model] enabling xFormers memory-efficient attention", flush=True)
            self.pipe.unet.enable_xformers_memory_efficient_attention()

        self.modules = {name: locate(self.pipe, name) for name in self.hook_names}
        self.features: dict[str, Features | None] = {
            name: None for name in self.hook_names
        }

    @torch.inference_mode()
    def run_with_cache(self, prompts: list[str], generator: torch.Generator):
        prompt_batch_size = len(prompts)
        output_cache: dict[str, list[torch.Tensor]] = {
            name: [] for name in self.hook_names
        }
        input_cache: dict[str, list[torch.Tensor]] | None = None
        if self.args.output_or_diff == "diff":
            input_cache = {name: [] for name in self.hook_names}
        handles = []

        for hook_name, module in self.modules.items():
            def make_hook(name: str):
                def hook(_module, inputs, output):
                    output_hidden = conditional_spatial_tokens(output, prompt_batch_size)
                    output_cache[name].append(
                        output_hidden.detach().to("cpu", dtype=self.storage_dtype)
                    )
                    if input_cache is not None:
                        if not inputs:
                            raise RuntimeError(f"Hook {name} did not receive positional input")
                        input_hidden = conditional_spatial_tokens(inputs[0], prompt_batch_size)
                        if input_hidden.shape != output_hidden.shape:
                            raise ValueError(
                                f"Input/output shape mismatch at {name}: "
                                f"{tuple(input_hidden.shape)} vs {tuple(output_hidden.shape)}"
                            )
                        input_cache[name].append(
                            input_hidden.detach().to("cpu", dtype=self.storage_dtype)
                        )
                return hook

            handles.append(module.register_forward_hook(make_hook(hook_name)))

        try:
            self.pipe(
                prompt=prompts,
                prompt_2=prompts,
                height=self.args.height,
                width=self.args.width,
                num_inference_steps=self.args.num_inference_steps,
                guidance_scale=self.args.guidance_scale,
                output_type="latent",
                generator=generator,
            )
        finally:
            for handle in handles:
                handle.remove()

        cached = {}
        for hook_name, step_outputs in output_cache.items():
            if not step_outputs:
                raise RuntimeError(f"No activations captured for {hook_name}")
            output_buffer = torch.stack(step_outputs, dim=1)
            if input_cache is None:
                cached[hook_name] = output_buffer
            else:
                if len(input_cache[hook_name]) != len(step_outputs):
                    raise RuntimeError(f"Input/output capture count mismatch at {hook_name}")
                input_buffer = torch.stack(input_cache[hook_name], dim=1)
                cached[hook_name] = output_buffer - input_buffer

        timesteps = self.pipe.scheduler.timesteps.detach().to("cpu")
        return cached, timesteps

    def make_shard(
        self,
        buffer: torch.Tensor,
        hook_name: str,
        timesteps: torch.Tensor,
    ) -> Dataset:
        batch_size, num_steps, seq_len, d_in = buffer.shape
        if timesteps.numel() != num_steps:
            raise RuntimeError(
                f"Captured {num_steps} steps at {hook_name}, but scheduler has "
                f"{timesteps.numel()} timesteps"
            )
        stride = self.args.cache_every_n_timesteps
        activations = buffer[:, ::stride].reshape(-1, seq_len, d_in)
        row_timesteps = (
            timesteps.to(torch.float32)
            .round()
            .to(torch.int64)[::stride]
            .repeat(batch_size)
        )
        if self.features[hook_name] is None:
            self.features[hook_name] = create_features(
                seq_len, d_in, self.args.storage_dtype
            )
            print(
                f"[shape] {hook_name}: tokens={seq_len}, channels={d_in}, "
                f"steps={num_steps}",
                flush=True,
            )
        return Dataset.from_dict(
            {"activations": activations, "timestep": row_timesteps},
            features=self.features[hook_name],
        )

    def collect_class(self, group: str, class_name: str, prompts: list[str]):
        if self.args.max_prompts_per_class is not None:
            prompts = prompts[: self.args.max_prompts_per_class]
        prompts = [prompt for prompt in prompts if prompt.strip()]
        if not prompts:
            print(f"[skip] no non-empty prompts: {group}/{class_name}", flush=True)
            return

        final_dirs = {
            hook: Path(self.args.save_root) / hook / group / safe_dirname(class_name)
            for hook in self.hook_names
        }
        tmp_dirs = {hook: path / ".tmp_shards" for hook, path in final_dirs.items()}

        completed = {
            hook: dataset_complete(path) for hook, path in final_dirs.items()
        }
        if self.args.skip_existing and all(completed.values()):
            print(f"[skip] existing datasets: {group}/{class_name}", flush=True)
            return
        if self.args.skip_existing and any(completed.values()):
            raise RuntimeError(
                f"Only some hooks are complete for {group}/{class_name}; refusing to "
                "create inconsistent hook datasets"
            )

        for path in final_dirs.values():
            path.mkdir(parents=True, exist_ok=True)
            if any(item for item in path.iterdir() if item.name != ".tmp_shards"):
                raise RuntimeError(f"Output directory is not empty: {path}")
        for path in tmp_dirs.values():
            if path.exists():
                shutil.rmtree(path)
            path.mkdir(parents=True)

        prompt_batches = list(batches(prompts, self.args.batch_size))
        print(f"[collect] {group}/{class_name}: {len(prompts)} prompts", flush=True)
        for batch_idx, prompt_batch in enumerate(
            tqdm(prompt_batches, desc=f"{group}/{class_name}")
        ):
            generator = torch.Generator(device=self.device).manual_seed(
                self.args.seed + batch_idx
            )
            cached, timesteps = self.run_with_cache(prompt_batch, generator)
            for hook_name, buffer in cached.items():
                shard = self.make_shard(buffer, hook_name, timesteps)
                shard.save_to_disk(
                    str(tmp_dirs[hook_name] / f"shard_{batch_idx:05d}"),
                    num_shards=1,
                )
                del shard
            del cached
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        for hook_name, output_dir in final_dirs.items():
            dataset = consolidate_shards(tmp_dirs[hook_name], output_dir)
            print(
                f"[done] {hook_name}/{group}/{class_name}: "
                f"{len(dataset)} rows -> {output_dir}",
                flush=True,
            )
            del dataset

    def run(self):
        prompts_by_group = filter_prompts(
            self.args, build_prompts(Path(self.args.csv_dir))
        )
        save_root = Path(self.args.save_root)
        save_root.mkdir(parents=True, exist_ok=True)
        manifest = {
            "model_type": "stable-diffusion-xl",
            "model_name": self.args.model_name,
            "hook_names": self.hook_names,
            "height": self.args.height,
            "width": self.args.width,
            "num_inference_steps": self.args.num_inference_steps,
            "guidance_scale": self.args.guidance_scale,
            "output_or_diff": self.args.output_or_diff,
            "cache_every_n_timesteps": self.args.cache_every_n_timesteps,
            "dtype": self.args.dtype,
            "variant": self.args.variant or None,
            "storage_dtype": self.args.storage_dtype,
            "csv_dir": self.args.csv_dir,
            "groups": {
                group: {name: len(prompts) for name, prompts in classes.items()}
                for group, classes in prompts_by_group.items()
            },
        }
        (save_root / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print_counts(prompts_by_group)
        for group, classes in prompts_by_group.items():
            for class_name, prompts in classes.items():
                self.collect_class(group, class_name, prompts)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Collect Stable Diffusion XL UNet activations for SAE training."
    )
    parser.add_argument(
        "--model_name",
        default="/data/jiangman/model/stable-diffusion-xl-base-1",
    )
    parser.add_argument("--hook_names", nargs="+", default=DEFAULT_HOOKS)
    parser.add_argument(
        "--save_root",
        "--new_cached_activations_path",
        dest="save_root",
        default="/data/jiangman/PEAK/SDXL/activations",
    )
    parser.add_argument("--csv_dir", default=str(ROOT / "data" / "csv"))
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--num_inference_steps", type=int, default=20)
    parser.add_argument("--guidance_scale", type=float, default=5.0)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--cache_every_n_timesteps", type=int, default=1)
    parser.add_argument("--max_prompts_per_class", type=int, default=None)
    parser.add_argument(
        "--include_groups",
        nargs="+",
        choices=["csv", "object", "style"],
        default=None,
    )
    parser.add_argument("--include_classes", nargs="+", default=None)
    parser.add_argument(
        "--output_or_diff",
        choices=["output", "diff"],
        default="output",
    )
    parser.add_argument("--dry_run_counts", action="store_true")
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--disable_xformers", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--dtype",
        choices=["bfloat16", "float16", "float32"],
        default="float16",
    )
    parser.add_argument(
        "--variant",
        default="fp16",
        help="Diffusers weight variant; pass an empty string for models without a variant",
    )
    parser.add_argument(
        "--storage_dtype",
        choices=["float16", "float32"],
        default="float16",
    )
    return parser.parse_args()


def validate_args(args):
    if args.height <= 0 or args.width <= 0 or args.height % 8 or args.width % 8:
        raise ValueError("--height and --width must be positive multiples of 8")
    if args.batch_size < 1:
        raise ValueError("--batch_size must be >= 1")
    if args.num_inference_steps < 1:
        raise ValueError("--num_inference_steps must be >= 1")
    if args.cache_every_n_timesteps < 1:
        raise ValueError("--cache_every_n_timesteps must be >= 1")
    if args.max_prompts_per_class is not None and args.max_prompts_per_class < 1:
        raise ValueError("--max_prompts_per_class must be >= 1")


def main():
    args = parse_args()
    validate_args(args)
    prompts_by_group = filter_prompts(args, build_prompts(Path(args.csv_dir)))
    if args.dry_run_counts:
        print_counts(prompts_by_group)
        return
    collector = SDXLActivationCollector(args)
    collector.run()


if __name__ == "__main__":
    main()
