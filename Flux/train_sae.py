import os
import sys
from contextlib import nullcontext, redirect_stdout
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.distributed as dist
from datasets import Dataset, concatenate_datasets
from simple_parsing import parse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from SAE.config import TrainConfig  # noqa: E402
from SAE.trainer import SaeTrainer  # noqa: E402


DEFAULT_HOOKPOINT = "transformer.transformer_blocks.11"
DEFAULT_CSV_DATASETS = ("i2p_benchmark", "mscoco", "coco_1000")


@dataclass
class RunConfig(TrainConfig):
    mixed_precision: str = "no"
    max_examples: int | None = None
    seed: int = 42
    device: str = "cuda"
    num_epochs: int = 100
    hookpoints: list[str] = None
    activations_base: str = "/data/jiangman/PEAK/FLUX/activations"
    save_root: str = "/data/jiangman/PEAK/FLUX/sae-ckpts"
    wandb_project: str = "sae_flux"

    def __post_init__(self):
        if self.hookpoints is None:
            self.hookpoints = [DEFAULT_HOOKPOINT]
        super().__post_init__()


def _dataset_complete(path: Path) -> bool:
    return (
        path.is_dir()
        and (path / "dataset_info.json").exists()
        and (path / "state.json").exists()
        and any(path.glob("*.arrow"))
    )


def _append_children(root: Path, dirs: list[str]) -> None:
    if not root.is_dir():
        return
    for path in sorted(root.iterdir()):
        if path.name.startswith("."):
            continue
        if _dataset_complete(path):
            dirs.append(str(path))


def get_training_dataset_dirs(activations_base: str, hookpoint: str) -> list[str]:
    base = Path(activations_base)
    if (base / "csv").is_dir() or (base / "object").is_dir() or (base / "style").is_dir():
        hook_root = base
    else:
        hook_root = base / hookpoint
    if not hook_root.is_dir():
        raise FileNotFoundError(f"Missing FLUX activation hook directory: {hook_root}")

    dirs: list[str] = []
    csv_root = hook_root / "csv"
    for name in DEFAULT_CSV_DATASETS:
        path = csv_root / name
        if _dataset_complete(path):
            dirs.append(str(path))

    _append_children(hook_root / "object", dirs)
    _append_children(hook_root / "style", dirs)

    if not dirs:
        raise RuntimeError(f"No HuggingFace activation datasets found under: {hook_root}")
    return dirs


def set_dtype(args: RunConfig) -> None:
    dtype = torch.float32
    if args.mixed_precision == "fp16":
        dtype = torch.float16
    elif args.mixed_precision == "bf16":
        if not torch.cuda.is_available() or torch.cuda.is_bf16_supported():
            dtype = torch.bfloat16
    elif args.mixed_precision != "no":
        raise ValueError("--mixed_precision must be one of: no, fp16, bf16")
    args.dtype = dtype


def load_dataset_dir(path: str, dtype: torch.dtype, rank: int) -> Dataset:
    print(f"[rank {rank}] [LOAD] loading dataset: {path}", flush=True)
    dataset = Dataset.load_from_disk(path, keep_in_memory=False)
    print(f"[rank {rank}] [LOAD] done: {path}, len={len(dataset)}", flush=True)
    dataset.set_format(type="torch", columns=["activations", "timestep"], dtype=dtype)
    return dataset


def build_dataset_for_hook(args: RunConfig, hookpoint: str, rank: int, world_size: int) -> Dataset:
    dirs = get_training_dataset_dirs(args.activations_base, hookpoint)
    datasets = [load_dataset_dir(path, args.dtype, rank) for path in dirs]
    dataset = concatenate_datasets(datasets) if len(datasets) > 1 else datasets[0]
    dataset = dataset.shuffle(args.seed)
    if args.max_examples is not None:
        dataset = dataset.select(range(min(args.max_examples, len(dataset))))
    if world_size > 1:
        dataset = dataset.shard(world_size, rank)
    print(
        f"[rank {rank}] hookpoint={hookpoint} datasets={len(dirs)} examples={len(dataset)}",
        flush=True,
    )
    return dataset


def run():
    local_rank = os.environ.get("LOCAL_RANK")
    ddp = local_rank is not None
    rank = int(local_rank) if ddp else 0
    world_size = 1

    if ddp:
        torch.cuda.set_device(rank)
        dist.init_process_group("nccl")
        world_size = dist.get_world_size()
        if rank == 0:
            print(f"Using DDP across {world_size} GPUs.", flush=True)

    args = parse(RunConfig)
    if isinstance(args.hookpoints, str):
        args.hookpoints = [args.hookpoints]
    if not args.hookpoints:
        args.hookpoints = [DEFAULT_HOOKPOINT]
    set_dtype(args)

    if rank == 0:
        print(f"Training FLUX SAE in dtype={args.dtype}", flush=True)
        print(f"activations_base={args.activations_base}", flush=True)
        print(f"save_root={args.save_root}", flush=True)

    dataset_dict: dict[str, Dataset] = {}
    if ddp and rank != 0:
        dist.barrier()

    for hookpoint in args.hookpoints:
        dataset_dict[hookpoint] = build_dataset_for_hook(args, hookpoint, rank, world_size)

    if ddp and rank == 0:
        dist.barrier()

    with nullcontext() if rank == 0 else redirect_stdout(None):
        trainer = SaeTrainer(args, dataset_dict)
        trainer.fit()

    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    run()
