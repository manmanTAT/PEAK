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
import numpy as np
from SAE.config import TrainConfig
from SAE.trainer import SaeTrainer
"""
CUDA_VISIBLE_DEVICES=0 python scripts/train.py \
    --target nudity \
    --content nudity \
    --hookpoints unet.up_blocks.1.attentions.1 \
    --effective_batch_size 4096 \
    --auxk_alpha 0.03125 \
    --expansion_factor 32 \
    --k 32 \
    --multi_topk False \
    --num_workers 4 \
    --num_epochs 10 \
    --dead_feature_threshold 10_000_000 \
    --lr 4e-4 \
    --lr_scheduler linear \
    --lr_warmup_steps 0 \
    --batch_topk True \
    --save_root "sae-ckpts/new_target/i2p_only" \
    --use_adv False
"""

@dataclass
class RunConfig(TrainConfig):
    mixed_precision: str = "no"

    max_examples: int | None = None
    """Maximum number of examples to use for training."""

    seed: int = 42
    """Random seed for shuffling the dataset."""
    device: str = "cuda"
    num_epochs: int = 50
    content: str = None
    target: str = None
    activations_base: str = "activations/laion-coco-aesthetic/stable-diffusion-v1-4/output"
    use_adv: bool = False

def get_content_dataset_dirs(content: str, activations_base: str, hookpoint: str, target: str,use_adv:bool):

    content = content.lower().strip()

    if content == "nudity":
        csv_parent = os.path.join(activations_base, hookpoint, "csv")
        
        dirs = []
        flags = {}

        for name, flag in [
            ("mscoco", 0),
            ("i2p_benchmark", 1),
        ]:
            path = os.path.join(csv_parent, name)
            if os.path.isdir(path):
                dirs.append(path)
                flags[path] = flag
        if use_adv:
            target = "nudity_adv"
            adv_parent = os.path.join(activations_base, hookpoint, "adv_tokens")
            if os.path.isdir(adv_parent):
                for sub in os.listdir(adv_parent):
                    full_path = os.path.join(adv_parent, sub)
                    if os.path.isdir(full_path):
                        dirs.append(full_path)
                        flags[full_path] = 1

    elif content == "object" or content == "style":
        parent_dir = os.path.join(activations_base, hookpoint, content)
        dirs = [
            os.path.join(parent_dir, name)
            for name in sorted(os.listdir(parent_dir))
            if os.path.isdir(os.path.join(parent_dir, name))
        ]
        flags = {d: (1 if os.path.basename(d) == target else 0) for d in dirs}
    else:
        raise ValueError("content must be one of: nudity, object, style")

    target_parent = os.path.join(activations_base, hookpoint, "target")
    target_dir = os.path.join(target_parent, target)
    if os.path.isdir(target_dir):
        if target_dir not in dirs:
            dirs.append(target_dir)
        flags[target_dir] = 3

    return {"dirs": dirs, "flags": flags}

def run():
    local_rank = os.environ.get("LOCAL_RANK")
    ddp = local_rank is not None
    rank = int(local_rank) if ddp else 0

    if ddp:
        torch.cuda.set_device(int(local_rank))
        dist.init_process_group("nccl")

        if rank == 0:
            print(f"Using DDP across {dist.get_world_size()} GPUs.")

    args = parse(RunConfig)
    # add output_or_diff to the run name
    args.run_name = f"{args.run_name}_{args.content}_{args.target}_{args.lambda_ca}_{args.lambda_cs}"

    dtype = torch.float32
    if args.mixed_precision == "fp16":
        dtype = torch.float16
    elif args.mixed_precision == "bf16" and torch.cuda.is_bf16_supported():
        dtype = torch.bfloat16
    args.dtype = dtype
    print(f"Training in {dtype=}")
    
    def _load_dir_with_flag(d: str, flag: int):
        print(f"[LOAD] loading dataset: {d}")
        ds = Dataset.load_from_disk(d, keep_in_memory=False)
        print(f"[LOAD] done: {d}, len={len(ds)}")
        ds = ds.add_column("flag", np.full(len(ds), int(flag), dtype=np.int64))
        ds.set_format(type="torch", columns=["activations", "timestep", "flag"], dtype=dtype)
        return ds
    
    dataset_dict = {}

    for hookpoint in args.hookpoints:
        info = get_content_dataset_dirs(args.content, args.activations_base, hookpoint, args.target,args.use_adv)
        dirs, flags = info["dirs"], info["flags"]

        dss = [_load_dir_with_flag(d, flags[d]) for d in dirs]
        dataset = concatenate_datasets(dss)

        dataset = dataset.shuffle(args.seed)
        if limit := args.max_examples:
            dataset = dataset.select(range(limit))

        if ddp:
            dataset = dataset.shard(dist.get_world_size(), rank)

        dataset_dict[hookpoint] = dataset
        if rank == 0:
            print(f"Loaded dataset for {hookpoint}")

    # Prevent ranks other than 0 from printing
    with nullcontext() if rank == 0 else redirect_stdout(None):
        trainer = SaeTrainer(args, dataset_dict)

        trainer.fit()

if __name__ == "__main__":
    run()
