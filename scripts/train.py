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
import sys
from contextlib import nullcontext, redirect_stdout
from dataclasses import dataclass

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import torch
import torch.distributed as dist
from datasets import Dataset, concatenate_datasets
from simple_parsing import parse
from SAE.config import TrainConfig
from SAE.trainer import SaeTrainer

@dataclass
class RunConfig(TrainConfig):
    mixed_precision: str = "no"
    max_examples: int | None = None
    seed: int = 42
    device: str = "cuda"
    num_epochs: int = 50
    activations_base: str = "/data/jiangman/PEAK/activations/laion-coco-aesthetic/stable-diffusion-v1-4/output"
    save_root: str = "/data/jiangman/PEAK/sae-ckpts"

def get_training_dataset_dirs(activations_base: str, hookpoint: str):
    hook_root = os.path.join(activations_base, hookpoint)
    dirs = []

    for name in ["i2p_benchmark", "mscoco","coco_1000"]:
        full_path = os.path.join(hook_root, "csv", name)
        if os.path.isdir(full_path):
            dirs.append(full_path)

    object_root = os.path.join(hook_root, "object")
    for name in sorted(os.listdir(object_root)):
        full_path = os.path.join(object_root, name)
        if os.path.isdir(full_path):
            dirs.append(full_path)

    style_root = os.path.join(hook_root, "style")
    for name in sorted(os.listdir(style_root)):
        full_path = os.path.join(style_root, name)
        if os.path.isdir(full_path):
            dirs.append(full_path)

    return dirs

def run():
    local_rank = os.environ.get("LOCAL_RANK")
    ddp = local_rank is not None
    rank = int(local_rank) if ddp else 0

    if ddp:
        torch.cuda.set_device(rank)
        dist.init_process_group("nccl")
        if rank == 0:
            print(f"Using DDP across {dist.get_world_size()} GPUs.")

    args = parse(RunConfig)

    dtype = torch.float32
    if args.mixed_precision == "fp16":
        dtype = torch.float16
    elif args.mixed_precision == "bf16" and torch.cuda.is_bf16_supported():
        dtype = torch.bfloat16
    args.dtype = dtype

    if rank == 0:
        print(f"Training in dtype={dtype}")

    def _load_dir(d: str):
        print(f"[rank {rank}] [LOAD] loading dataset: {d}", flush=True)
        ds = Dataset.load_from_disk(d, keep_in_memory=False)
        print(f"[rank {rank}] [LOAD] done: {d}, len={len(ds)}", flush=True)
        ds.set_format(type="torch", columns=["activations", "timestep"], dtype=dtype)
        return ds

    dataset_dict = {}

    if not ddp or rank == 0:
        for hookpoint in args.hookpoints:
            dirs = get_training_dataset_dirs(args.activations_base, hookpoint)
            dss = [_load_dir(d) for d in dirs]
            dataset = concatenate_datasets(dss)

            dataset = dataset.shuffle(args.seed)
            if limit := args.max_examples:
                dataset = dataset.select(range(limit))

            if ddp:
                dataset = dataset.shard(dist.get_world_size(), rank)

            dataset_dict[hookpoint] = dataset
            print(f"[rank {rank}] Loaded dataset for {hookpoint}", flush=True)

    if ddp:
        dist.barrier()

        if rank != 0:
            for hookpoint in args.hookpoints:
                dirs = get_training_dataset_dirs(args.activations_base, hookpoint)
                dss = [_load_dir(d) for d in dirs]
                dataset = concatenate_datasets(dss)

                dataset = dataset.shuffle(args.seed)
                if limit := args.max_examples:
                    dataset = dataset.select(range(limit))

                dataset = dataset.shard(dist.get_world_size(), rank)

                dataset_dict[hookpoint] = dataset
                print(f"[rank {rank}] Loaded dataset for {hookpoint}", flush=True)

    with nullcontext() if rank == 0 else redirect_stdout(None):
        trainer = SaeTrainer(args, dataset_dict)
        trainer.fit()

if __name__ == "__main__":
    run()
