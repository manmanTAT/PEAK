"""Train sparse autoencoders on activations collected from SDXL's UNet.

This is the SDXL counterpart of ``scripts/train.py`` and
``Flux/train_sae.py``.  It consumes the Hugging Face datasets written by
``collect_activations_unlearn_canvas_sdxl.py``::

    ACTIVATIONS_BASE/<hookpoint>/<csv|object|style>/<dataset>/

Each dataset example must contain ``activations`` with shape
``[spatial_tokens, channels]`` and a scalar ``timestep``.
"""

import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
from datasets import Dataset, concatenate_datasets
from simple_parsing import parse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from SAE.config import TrainConfig  # noqa: E402
from SAE.trainer import SaeTrainer  # noqa: E402


DEFAULT_HOOKPOINTS = (
    "unet.up_blocks.1.attentions.1",
    "unet.up_blocks.1.attentions.2",
)
DEFAULT_CSV_DATASETS = ("i2p_benchmark", "mscoco", "coco_1000")


@dataclass
class RunConfig(TrainConfig):
    """SDXL-specific defaults in addition to the shared SAE configuration."""

    mixed_precision: str = "no"
    max_examples: int | None = None
    seed: int = 42
    device: str = "cuda"
    num_epochs: int = 100
    hookpoints: list[str] | None = None
    activations_base: str = "/data/jiangman/PEAK/SDXL/activations"
    save_root: str = "/data/jiangman/PEAK/SDXL/sae-ckpts"
    wandb_project: str = "sae_sdxl"

    def __post_init__(self):
        if self.hookpoints is None:
            self.hookpoints = list(DEFAULT_HOOKPOINTS)
        super().__post_init__()


def dataset_complete(path: Path) -> bool:
    """Return whether *path* looks like a complete Dataset.save_to_disk output."""
    return (
        path.is_dir()
        and (path / "dataset_info.json").is_file()
        and (path / "state.json").is_file()
        and any(path.glob("*.arrow"))
    )


def append_dataset_children(root: Path, paths: list[Path]) -> None:
    if not root.is_dir():
        return
    for path in sorted(root.iterdir()):
        if not path.name.startswith(".") and dataset_complete(path):
            paths.append(path)


def get_training_dataset_dirs(
    activations_base: str, hookpoint: str
) -> list[Path]:
    """Find CSV, object, and style activation datasets for one hookpoint."""
    hook_root = Path(activations_base) / hookpoint
    if not hook_root.is_dir():
        raise FileNotFoundError(
            f"Missing SDXL activation hook directory: {hook_root}. "
            "Pass the same --activations_base and --hookpoints used while collecting."
        )

    paths: list[Path] = []
    for name in DEFAULT_CSV_DATASETS:
        path = hook_root / "csv" / name
        if dataset_complete(path):
            paths.append(path)

    append_dataset_children(hook_root / "object", paths)
    append_dataset_children(hook_root / "style", paths)

    if not paths:
        raise RuntimeError(
            f"No complete Hugging Face activation datasets found under {hook_root}"
        )
    return paths


def set_dtype(args: RunConfig) -> None:
    if args.mixed_precision == "no":
        args.dtype = torch.float32
    elif args.mixed_precision == "fp16":
        args.dtype = torch.float16
    elif args.mixed_precision == "bf16":
        if args.device.startswith("cuda") and not torch.cuda.is_bf16_supported():
            raise RuntimeError("This CUDA device does not support bfloat16 training")
        args.dtype = torch.bfloat16
    else:
        raise ValueError("--mixed_precision must be one of: no, fp16, bf16")


def load_dataset_dir(path: Path, dtype: torch.dtype) -> Dataset:
    print(f"[LOAD] loading dataset: {path}", flush=True)
    dataset = Dataset.load_from_disk(str(path), keep_in_memory=False)
    required_columns = {"activations", "timestep"}
    missing = required_columns.difference(dataset.column_names)
    if missing:
        raise ValueError(f"Dataset {path} is missing columns: {sorted(missing)}")
    if len(dataset) == 0:
        raise ValueError(f"Dataset is empty: {path}")

    feature = dataset.features["activations"]
    shape = getattr(feature, "shape", None)
    if shape is None or len(shape) != 2:
        raise ValueError(
            f"Dataset {path} must store 2-D activations [tokens, channels]; "
            f"found feature {feature!r}"
        )
    dataset.set_format(
        type="torch", columns=["activations", "timestep"], dtype=dtype
    )
    print(f"[LOAD] done: len={len(dataset)}, activation_shape={tuple(shape)}", flush=True)
    return dataset


def build_dataset_for_hook(args: RunConfig, hookpoint: str) -> Dataset:
    paths = get_training_dataset_dirs(args.activations_base, hookpoint)
    datasets = [load_dataset_dir(path, args.dtype) for path in paths]

    shapes = {
        tuple(dataset.features["activations"].shape) for dataset in datasets
    }
    if len(shapes) != 1:
        raise ValueError(
            f"Activation shape mismatch among datasets for {hookpoint}: {sorted(shapes)}"
        )

    dataset = concatenate_datasets(datasets) if len(datasets) > 1 else datasets[0]
    # Keep only the permutation indices in RAM.  Without this, datasets writes
    # an indices cache beside the activation shards, which breaks when the
    # (often large and shared) activation directory is mounted read-only.
    dataset = dataset.shuffle(seed=args.seed, keep_in_memory=True)
    if args.max_examples is not None:
        if args.max_examples < 1:
            raise ValueError("--max_examples must be at least 1")
        dataset = dataset.select(range(min(args.max_examples, len(dataset))))

    print(
        f"[DATA] hookpoint={hookpoint}, datasets={len(paths)}, "
        f"examples={len(dataset)}, activation_shape={next(iter(shapes))}",
        flush=True,
    )
    return dataset


def validate_training_shapes(args: RunConfig, datasets: dict[str, Dataset]) -> None:
    sample_sizes = {
        hook: dataset.features["activations"].shape[0]
        for hook, dataset in datasets.items()
    }
    if len(set(sample_sizes.values())) != 1:
        raise ValueError(
            "The shared SaeTrainer requires equal spatial-token counts across hooks; "
            f"found {sample_sizes}"
        )

    sample_size = next(iter(sample_sizes.values()))
    if args.effective_batch_size < sample_size:
        raise ValueError(
            f"--effective_batch_size ({args.effective_batch_size}) must be at least "
            f"the number of spatial tokens per example ({sample_size})"
        )
    if args.effective_batch_size % sample_size:
        raise ValueError(
            f"--effective_batch_size ({args.effective_batch_size}) must be divisible "
            f"by the spatial-token count ({sample_size})"
        )

    batch_size = args.effective_batch_size // sample_size
    too_small = {hook: len(ds) for hook, ds in datasets.items() if len(ds) < batch_size}
    if too_small:
        raise ValueError(
            f"Datasets are too small for per-device batch size {batch_size}: {too_small}"
        )


def run() -> None:
    args = parse(RunConfig)
    if isinstance(args.hookpoints, str):
        args.hookpoints = [args.hookpoints]
    if not args.hookpoints:
        args.hookpoints = list(DEFAULT_HOOKPOINTS)
    if args.num_workers < 0:
        raise ValueError("--num_workers cannot be negative")
    if args.num_workers == 0:
        # PyTorch only accepts these DataLoader options with worker processes.
        args.persistent_workers = False
        args.prefetch_factor = None

    if "LOCAL_RANK" in os.environ:
        raise RuntimeError(
            "SDXL/train_sae.py currently trains one synchronized set of SAEs per "
            "process; launch it with python and select one GPU via CUDA_VISIBLE_DEVICES, "
            "not with torchrun."
        )
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA training requested, but torch.cuda.is_available() is false")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    set_dtype(args)

    print(f"Training SDXL SAE in dtype={args.dtype}", flush=True)
    print(f"hookpoints={args.hookpoints}", flush=True)
    print(f"activations_base={args.activations_base}", flush=True)
    print(f"save_root={args.save_root}", flush=True)

    dataset_dict = {
        hookpoint: build_dataset_for_hook(args, hookpoint)
        for hookpoint in args.hookpoints
    }
    validate_training_shapes(args, dataset_dict)

    trainer = SaeTrainer(args, dataset_dict)
    trainer.fit()


if __name__ == "__main__":
    run()
