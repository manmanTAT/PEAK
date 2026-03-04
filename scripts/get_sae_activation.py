# import debugpy

# # 查找一个未被占用的端口，例如 6789
# DEBUG_PORT = 12138
# debugpy.listen(("localhost", DEBUG_PORT))

# # 打印消息告知调试器已准备好
# print(f"Waiting for debugger to attach on port {DEBUG_PORT}...")

# # 暂停执行，等待调试器连接
# debugpy.wait_for_client()
# print("Debugger attached!")

import os,sys,traceback
import torch
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]  # .../SAeUron
sys.path.insert(0, str(ROOT))
from SAE.sae import Sae
from collections import defaultdict
from datasets import Dataset
from dataclasses import dataclass
from typing import  Dict, List, Optional, Tuple
from math import ceil
from tqdm import tqdm
from torch.utils.data import DataLoader

@dataclass
class ExtractConfig:
    activations_base: str  
    hookpoint: str  
    content: str           
    target: str            
    mixed_precision: str = "no"  
    seed: int = 42
    batch_size: int = 256
    shuffle: bool = False
    device: str = "cuda"
    keep_in_memory: bool = False


def _resolve_dtype(mixed_precision: str) -> torch.dtype:
    if mixed_precision == "fp16":
        return torch.float16
    if mixed_precision == "bf16" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float32


def _list_class_dirs(parent_dir: str) -> List[str]:
    if not os.path.isdir(parent_dir):
        raise ValueError(f"Directory not found: {parent_dir}")
    dirs = [
        os.path.join(parent_dir, name)
        for name in sorted(os.listdir(parent_dir))
        if os.path.isdir(os.path.join(parent_dir, name))
    ]
    return dirs


def get_dataset_dirs(
    content: str, activations_base: str, hookpoint: str, target: str
) -> Tuple[List[str], Dict[str, int], Dict[str, Tuple[str, str]]]:
    """
    Returns:
      dirs: list of dataset dirs to load
      flags: mapping dir -> flag (0/1/3)
      meta: mapping dir -> (group, class_name)
    """
    content = content.lower().strip()
    dirs: List[str] = []
    meta: Dict[str, Tuple[str, str]] = {}

    if content == "nudity":
        parent = os.path.join(activations_base, hookpoint, "csv")
        d_coco_1000 = os.path.join(parent, "coco_1000")
        # d_coco = os.path.join(parent, "mscoco")
        # d_i2p = os.path.join(parent, "i2p_benchmark")
        for d in [ d_coco_1000]:  
            if not os.path.isdir(d):
                raise ValueError(f"Missing dataset dir: {d}")
        dirs = [d_coco_1000] # 
        # meta[d_coco] = ("csv", "mscoco")
        meta[d_coco_1000] = ("csv", "coco_1000")
        # meta[d_i2p] = ("csv", "i2p_benchmark")

    elif content in ("object", "style"):
        parent_dir = os.path.join(activations_base, hookpoint, content)
        dirs = _list_class_dirs(parent_dir)
        for d in dirs:
            cls = os.path.basename(d)
            meta[d] = (content, cls)

    else:
        raise ValueError("content must be one of: nudity, object, style")

    # Always try to add target-group dir (if exists), and flag it as 3
    target_parent = os.path.join(activations_base, hookpoint, "target")
    target_dir = os.path.join(target_parent, target)
    if os.path.isdir(target_dir):
        if target_dir not in dirs:
            dirs.append(target_dir)
        meta[target_dir] = ("target", target)

    return dirs, meta

@torch.no_grad()
def sae_encode_topk_with_builtin(sae: Sae, acts: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    x = acts.to(sae.device, dtype=sae.dtype, non_blocking=True)

    enc = sae.encode(x)  # EncoderOutput
    top_act = enc.top_acts
    top_idx = enc.top_indices

    B, S, _ = acts.shape
    k_eff = top_act.shape[-1]

    # PatchTopK: [B*S, k] -> [B, S, k]
    top_act = top_act.reshape(B, S, k_eff).to(torch.float16).cpu()
    top_idx = top_idx.reshape(B, S, k_eff).to(torch.int32).cpu()
    return top_idx, top_act


@torch.no_grad()
def extract_dirs_and_process(cfg: ExtractConfig, sae, save_dir: str):
    dtype = _resolve_dtype(cfg.mixed_precision)
    device = torch.device(cfg.device)

    saver = StreamingSparseSaver(save_dir=save_dir)

    # 单 hookpoint
    hookpoint = cfg.hookpoint
    dirs, meta = get_dataset_dirs(cfg.content, cfg.activations_base, hookpoint, cfg.target)

    for d in dirs:
        group, class_name = meta[d]
        class_key = f"target/{class_name}" if group == "target" else class_name

        print(f"Processing dir={d} as class_key={class_key}")

        ds = Dataset.load_from_disk(d, keep_in_memory=cfg.keep_in_memory)
        ds.set_format(type="torch", columns=["activations", "timestep"], dtype=dtype)
        loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=False, num_workers=8, pin_memory=True)

        try:

            for batch in tqdm(loader, desc=class_key):
                    
                acts = batch["activations"].to(device, non_blocking=True)
                ts = batch["timestep"].cpu()

                buckets = defaultdict(list)
                for i in range(len(ts)):
                    buckets[int(ts[i].item())].append(i)

                top_idx_all, top_act_all = sae_encode_topk_with_builtin(sae, acts)  # [B,S,k] CPU

                # 3) 再按 timestep 分别保存（只做 CPU index_select）
                for t_int, idxs in buckets.items():
                    idxs_t_cpu = torch.tensor(idxs, dtype=torch.long)  # CPU tensor
                    saver.add(
                        class_key,
                        t_int,
                        top_idx_all.index_select(0, idxs_t_cpu),
                        top_act_all.index_select(0, idxs_t_cpu),
                    )
        except Exception:
            print(f"[{class_key}] EXCEPTION!", file=sys.stderr, flush=True)
            traceback.print_exc()
            raise
        finally:
            print(f"[{class_key}] FINALLY: about to flush_all()", file=sys.stderr, flush=True)
            saver.flush_all()
            print(f"[{class_key}] FINALLY: flush_all() done", file=sys.stderr, flush=True)

class StreamingSparseSaver:
    def __init__(
        self,
        save_dir: str,
        flush_every_n_samples: int = 1000,
        max_buffer_bytes: Optional[int] = None,  # optional safety valve
        use_atomic_write: bool = True,
    ):
        self.save_dir = save_dir
        self.flush_every_n_samples = int(flush_every_n_samples)
        self.max_buffer_bytes = max_buffer_bytes
        self.use_atomic_write = use_atomic_write

        self._buf_idx: Dict[Tuple[str, int], List[torch.Tensor]] = defaultdict(list)
        self._buf_act: Dict[Tuple[str, int], List[torch.Tensor]] = defaultdict(list)
        self._buf_samples: Dict[Tuple[str, int], int] = defaultdict(int)
        self._buf_bytes: Dict[Tuple[str, int], int] = defaultdict(int)

        self._file_id: Dict[Tuple[str, int], int] = defaultdict(int)

    def add(self, class_key: str, timestep_int: int, top_idx: torch.Tensor, top_act: torch.Tensor):
        if top_idx.device.type != "cpu" or top_act.device.type != "cpu":
            raise ValueError("top_idx/top_act must be CPU tensors")

        key = (class_key, int(timestep_int))

        self._buf_idx[key].append(top_idx)
        self._buf_act[key].append(top_act)

        n = int(top_idx.shape[0])
        self._buf_samples[key] += n

        # rough bytes accounting
        self._buf_bytes[key] += top_idx.numel() * top_idx.element_size()
        self._buf_bytes[key] += top_act.numel() * top_act.element_size()

        if self._buf_samples[key] >= self.flush_every_n_samples:
            self._flush_key(key)
        elif self.max_buffer_bytes is not None and self._buf_bytes[key] >= self.max_buffer_bytes:
            self._flush_key(key)

    def _flush_key(self, key: Tuple[str, int]):
        """Flush as many full chunks as possible for this key."""
        class_key, timestep_int = key
        idx_list = self._buf_idx.get(key, [])
        if not idx_list:
            return

        # concatenate current buffer
        idx_cat = torch.cat(self._buf_idx[key], dim=0)
        act_cat = torch.cat(self._buf_act[key], dim=0)

        total = int(idx_cat.shape[0])
        offset = 0

        t_dir = os.path.join(self.save_dir, class_key, f"timestep_{timestep_int}")
        os.makedirs(t_dir, exist_ok=True)

        # write full chunks of flush_every_n_samples
        while total - offset >= self.flush_every_n_samples:
            chunk_idx = idx_cat[offset : offset + self.flush_every_n_samples]
            chunk_act = act_cat[offset : offset + self.flush_every_n_samples]
            self._write_one_file(t_dir, key, chunk_idx, chunk_act)
            offset += self.flush_every_n_samples

        # keep remainder in buffer
        if offset == total:
            # no remainder
            self._buf_idx[key].clear()
            self._buf_act[key].clear()
            self._buf_samples[key] = 0
            self._buf_bytes[key] = 0
        else:
            rem_idx = idx_cat[offset:]
            rem_act = act_cat[offset:]

            self._buf_idx[key] = [rem_idx]
            self._buf_act[key] = [rem_act]
            self._buf_samples[key] = int(rem_idx.shape[0])

            self._buf_bytes[key] = (
                rem_idx.numel() * rem_idx.element_size() + rem_act.numel() * rem_act.element_size()
            )

    def _write_one_file(self, t_dir: str, key: Tuple[str, int], top_idx: torch.Tensor, top_act: torch.Tensor):
        file_id = self._file_id[key]
        self._file_id[key] += 1

        out = {
            "top_idx": top_idx,
            "top_act": top_act,
            "class_key": key[0],
            "timestep": int(key[1]),
            "num_samples": int(top_idx.shape[0]),
        }

        final_path = os.path.join(t_dir, f"chunk_{file_id:05d}.pt")
        if self.use_atomic_write:
            tmp_path = final_path + ".tmp"
            torch.save(out, tmp_path)
            os.replace(tmp_path, final_path)
        else:
            torch.save(out, final_path)

    def flush_all(self):
        # flush remaining remainder buffers (even if < flush_every_n_samples)
        keys = list(self._buf_idx.keys())
        for key in keys:
            if self._buf_samples.get(key, 0) > 0:
                class_key, timestep_int = key
                t_dir = os.path.join(self.save_dir, class_key, f"timestep_{timestep_int}")
                os.makedirs(t_dir, exist_ok=True)

                idx_cat = torch.cat(self._buf_idx[key], dim=0)
                act_cat = torch.cat(self._buf_act[key], dim=0)
                self._write_one_file(t_dir, key, idx_cat, act_cat)

                self._buf_idx[key].clear()
                self._buf_act[key].clear()
                self._buf_samples[key] = 0
                self._buf_bytes[key] = 0

        total_files = sum(self._file_id.values())
        total_pairs = len(self._file_id)
        print(f"Saved buffered sparse activations to: {self.save_dir}")
        print(f"Total (class,timestep) pairs written: {total_pairs}, total chunk files: {total_files}")


if __name__ == "__main__":
    cfg = ExtractConfig(
        activations_base="activations/laion-coco-aesthetic/stable-diffusion-v1-4/output",
        hookpoint="unet.up_blocks.1.attentions.1",
        content="object",
        target="Pikachu",
        mixed_precision="fp16",
        batch_size=100,
        shuffle=False,
        device="cuda",
    )

    hookpoint = cfg.hookpoint
    checkpoint_path = "/data/jiangman/SAeUron/sae-ckpts/sae_stable-diffusion-v1-4/batch_topk_expansion_factor16_k32_multi_topkFalse_auxk_alpha0.03125_object_Snoopy_0.0_0.0/step-00012501"
    save_dir = os.path.join("/data/jiangman/SAeUron/activations/laion-coco-aesthetic/sae_activation",hookpoint,cfg.content,"step-00012501")

    sae = Sae.load_from_disk(os.path.join(checkpoint_path, hookpoint), device="cuda").eval()
    sae = sae.to(dtype=torch.float16)
    sae.cfg.batch_topk = False
    sae.cfg.sample_topk = False

    extract_dirs_and_process(cfg, sae, save_dir)

