# import debugpy

# # 查找一个未被占用的端口，例如 6789
# DEBUG_PORT = 12138
# debugpy.listen(("localhost", DEBUG_PORT))

# # 打印消息告知调试器已准备好
# print(f"Waiting for debugger to attach on port {DEBUG_PORT}...")

# # 暂停执行，等待调试器连接
# debugpy.wait_for_client()
# print("Debugger attached!")

from time import time
import torch
from datasets import Dataset
from safetensors.torch import load_model
from torch import Tensor
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import get_scheduler
import numpy as np
from SAE.utils import geometric_median
import math
from .config import TrainConfig
from .sae import Sae
import torch.nn.functional as F

def build_target_proto_from_buffer(sae, x_target, k, token_frac=0.05):

    zt = sae.encode_sparse(x_target)

    score = zt.norm(dim=-1)

    sample = zt.shape[0]
    q = max(1, int(sample * token_frac))

    top_idx = torch.topk(score, q).indices
    z_sel = zt[top_idx]

    z_mean = z_sel.mean(0, keepdim=True)

    vals, inds = torch.topk(z_mean, k=k, dim=-1)

    proto = torch.zeros_like(z_mean)
    proto.scatter_(1, inds, vals)

    return F.normalize(proto, dim=-1)

class SaeTrainer:
    def __init__(self, cfg: TrainConfig, dataset_dict: dict[str, Dataset]):
        self.cfg = cfg
        # Ensure hookpoints is a list[str], not a single string
        if isinstance(self.cfg.hookpoints, str):
            self.cfg.hookpoints = [self.cfg.hookpoints]

        self.dataset_dict = dataset_dict

        self.target_acts = {}          
        self.target_timesteps = {}   
        self.target_proto = {hook: None for hook in self.cfg.hookpoints}    

        for hook, ds in self.dataset_dict.items():
            flags = np.asarray(ds["flag"], dtype=np.int64)
            idx3 = np.where(flags == 3)[0]
            if len(idx3) == 0:
                raise ValueError(f"[{hook}] expected >=1 target row (flag=3), got 0")

            rows = ds.select(idx3.tolist())
            t_list = rows["timestep"]
            acts = [r["activations"] for r in rows]

            order = np.argsort(np.asarray(t_list, dtype=np.int64))
            acts = [acts[i] for i in order]
            t_list = [t_list[i] for i in order]


            tgt = torch.stack(acts, dim=0).detach().contiguous()
            self.target_acts[hook] = tgt
            self.target_timesteps[hook] = t_list

            keep_idx = np.where(flags != 3)[0].tolist()
            self.dataset_dict[hook] = ds.select(keep_idx)

        self.num_examples = len(self.dataset_dict[list(self.dataset_dict.keys())[0]])


        input_widths = {
            hook: dataset[0]["activations"].shape[-1]
            for hook, dataset in self.dataset_dict.items()
        }
        self.sample_size = dataset_dict[list(dataset_dict.keys())[0]][0][
            "activations"
        ].shape[-2]
        device = torch.device(cfg.device)

        self.saes = {
            hook: Sae(input_widths[hook], cfg.sae, device, dtype=cfg.dtype)
            for hook in self.cfg.hookpoints
        }
        
        print(self.saes)
        self.effective_batch_size = self.cfg.effective_batch_size
        self.batch_size = self.effective_batch_size // self.sample_size
        print(f"Batch size: {self.batch_size}")
        self.increment_tokens = (
            self.effective_batch_size
            if not self.saes[self.cfg.hookpoints[0]].cfg.sample_topk
            else self.batch_size
        )
        pgs = [
            {
                "params": sae.parameters(),
                "lr": cfg.lr or 2e-4 / (sae.num_latents / (2**14)) ** 0.5,
            }
            for sae in self.saes.values()
        ]
        # Dedup the learning rates we're using, sort them, round to 2 decimal places
        lrs = [f"{lr:.2e}" for lr in sorted(set(pg["lr"] for pg in pgs))]
        print(f"Learning rates: {lrs}" if len(lrs) > 1 else f"Learning rate: {lrs[0]}")

        if cfg.dtype in {torch.float16, torch.bfloat16}:
            try:
                from bitsandbytes.optim import Adam8bit as Adam

                print("Using 8-bit Adam from bitsandbytes")
            except ImportError:
                print("bitsandbytes 8-bit Adam not available, using torch.optim.Adam")
                print("Run `pip install bitsandbytes` for less memory usage.")
                from torch.optim import Adam
        else:
            from torch.optim import Adam

            print("Using torch.optim.Adam")
            # from openai repo for Adam in full precision
            for d in pgs:
                d["eps"] = 6.25e-10
                d["fused"] = True

        self.global_step = 0
        self.num_tokens_since_fired = {
            name: torch.zeros(sae.num_latents, device=device, dtype=torch.long)
            for name, sae in self.saes.items()
        }
        self.optimizer = Adam(pgs)
        

    def load_state(self, path: str):
        """Load the trainer state from disk."""
        device = self.cfg.device

        # Load the train state first so we can print the step number
        train_state = torch.load(
            f"{path}/state.pt", map_location=device, weights_only=True
        )
        self.global_step = train_state["global_step"]
        self.num_tokens_since_fired = train_state["num_tokens_since_fired"]

        print(
            f"\033[92mResuming training at step {self.global_step} from '{path}'\033[0m"
        )

        lr_state = torch.load(
            f"{path}/lr_scheduler.pt", map_location=device, weights_only=True
        )
        self._pending_lr_state = lr_state
        opt_state = torch.load(
            f"{path}/optimizer.pt", map_location=device, weights_only=True
        )
        self.optimizer.load_state_dict(opt_state)
        # self.lr_scheduler.load_state_dict(lr_state)

        for name, sae in self.saes.items():
            load_model(sae, f"{path}/{name}/sae.safetensors", device=str(device))

    def fit(self):
        # Use Tensor Cores even for fp32 matmuls
        torch.set_float32_matmul_precision("high")

        num_sae_params = sum(
            p.numel() for s in self.saes.values() for p in s.parameters()
        )
        print(f"Number of SAE parameters: {num_sae_params:_}")

        device = torch.device(self.cfg.device)

        from torch.utils.data import Sampler
        class _ListBatchSampler(Sampler):
            def __init__(self, batches): self.batches = batches
            def __iter__(self): yield from self.batches
            def __len__(self): return len(self.batches)

        B = self.batch_size
        if B % 2 != 0:
            raise ValueError(f"batch_size must be even to enforce 1:1, got {B}")
        half = B // 2
        ref_hook = next(iter(self.dataset_dict.keys()))
        ref_ds = self.dataset_dict[ref_hook]
        flags_all = torch.from_numpy(np.asarray(ref_ds["flag"], dtype=np.int64))

        idx0 = torch.where(flags_all == 0)[0].tolist()
        idx1 = torch.where(flags_all == 1)[0].tolist()
        if len(idx0) == 0 or len(idx1) == 0:
            raise ValueError("Need both flag=0 and flag=1 samples after removing target (flag=3).")
        
        batches_per_epoch = len(ref_ds)//B
        total_batches = batches_per_epoch * self.cfg.num_epochs

        num_optimizer_steps = math.ceil(total_batches / self.cfg.grad_acc_steps)
        self.lr_scheduler = get_scheduler(
            name=self.cfg.lr_scheduler,
            optimizer=self.optimizer,
            num_warmup_steps=self.cfg.lr_warmup_steps,
            num_training_steps=num_optimizer_steps
        )

        if hasattr(self, "_pending_lr_state"):
            self.lr_scheduler.load_state_dict(self._pending_lr_state)
            del self._pending_lr_state

        g_base_seed = int(getattr(self.cfg, "seed", 42))

        pbar = tqdm(
            desc="Training",
            initial=self.global_step,
            total=total_batches,
        )
        
        did_fire = {
            name: torch.zeros(sae.num_latents, device=device, dtype=torch.bool)
            for name, sae in self.saes.items()
        }
        num_tokens_in_step = 0

        # Initialize disk I/O stats

        for epoch in range(self.cfg.num_epochs):
            # ---- 每个 epoch 都重新打乱，保证覆盖面扩大 ----
            g = torch.Generator().manual_seed(g_base_seed + epoch)

            # 打乱 idx1（关键：扩大 flag=1 覆盖面）
            idx1_perm = [idx1[i] for i in torch.randperm(len(idx1), generator=g).tolist()]
            # idx0 也可打乱（非必须，但更均匀）
            idx0_perm = [idx0[i] for i in torch.randperm(len(idx0), generator=g).tolist()]

            # 生成本 epoch 的 batches
            batches = []
            p0 = 0
            p1 = 0
            for _ in range(batches_per_epoch):
                b = []
                # half 个 0（0 少，所以会循环复用）
                for _ in range(half):
                    b.append(idx0_perm[p0 % len(idx0_perm)])
                    p0 += 1
                # half 个 1（1 多，打乱后尽量不重复）
                for _ in range(half):
                    b.append(idx1_perm[p1 % len(idx1_perm)])
                    p1 += 1

                # 可选：打散 batch 内顺序，避免前半永远是0后半永远是1
                # 如果你坚持不要，可以删掉这 3 行
                perm = torch.randperm(len(b), generator=g).tolist()
                b = [b[i] for i in perm]

                batches.append(b)
            
            batch_sampler = _ListBatchSampler(batches)
            dataloaders = {
            hook: DataLoader(
                    ds,
                    batch_sampler=batch_sampler,
                    num_workers=self.cfg.num_workers,
                    persistent_workers=self.cfg.persistent_workers,
                    prefetch_factor=self.cfg.prefetch_factor,
                )
                for hook, ds in self.dataset_dict.items()
            }

            for batch_dict in zip(*dataloaders.values()):
                hidden_dict = {}
                flag_dict = {}
                for hook, batch in zip(dataloaders.keys(), batch_dict):
                    hidden_dict[hook] = batch["activations"]
                    flag_dict[hook] = batch["flag"]

                # Bookkeeping for dead feature detection
                num_tokens_in_step += self.increment_tokens
                # initialize target prototype after warmup
                if (
                    self.target_proto[self.cfg.hookpoints[0]] is None
                    and self.global_step >= self.cfg.concept_warmup
                ):
                    print("Building target prototypes...")
                    for hook in self.cfg.hookpoints:
                        sae = self.saes[hook]
                        with torch.no_grad():
                            x_target = self.target_acts[hook].to(device)

                            proto = build_target_proto_from_buffer(
                                sae,
                                x_target,
                                sae.cfg.k,
                                token_frac=0.05
                            )

                        self.target_proto[hook] = proto.detach().to(device)

                    print("Target prototypes initialized.")

                for name in self.cfg.hookpoints:
                    hiddens = hidden_dict[name]
                    raw = self.saes[name]

                    # On the first iteration, initialize the decoder bias
                    if self.global_step == 0:
                        hiddens_input = hiddens.view(-1, hiddens.shape[-1])
                        median = geometric_median(hiddens_input.to(device))
                        median = median.to(raw.device)
                        raw.b_dec.data = median.to(raw.dtype)

                    # Make sure the W_dec is still unit-norm
                    if raw.cfg.normalize_decoder:
                        raw.set_decoder_norm_to_unit_norm()

                    acc_steps = self.cfg.grad_acc_steps
                    wrapped = raw

                    flags = flag_dict[name] 
                    target_norm = self.target_proto[name]
                    if target_norm is None:
                        target_norm = None
                    for chunk_hiddens, chunk_flags in zip(
                        hiddens.chunk(self.cfg.micro_acc_steps),
                        flags.chunk(self.cfg.micro_acc_steps),
                    ): 
                        chunk_hiddens = chunk_hiddens.to(device)
                        chunk_flags = chunk_flags.to(device)
                        
                        out = wrapped(
                            chunk_hiddens,
                            dead_mask=(
                                self.num_tokens_since_fired[name]
                                > self.cfg.dead_feature_threshold
                                if self.cfg.auxk_alpha > 0
                                else None
                            ),
                        )
                        z = out.sparse_tensor    # [bs*S, L]
                        z_norm = F.normalize(z,dim=-1)
                        if target_norm is not None:
                            sim = torch.matmul(z_norm, target_norm.T)
                            repeat_flags = chunk_flags.repeat_interleave(self.sample_size, dim=0).unsqueeze(1)
                            flags_attraction = sim * repeat_flags
                            flags_separation = sim * (1 - repeat_flags)
                            loss_ca = -(flags_attraction.sum()/(repeat_flags.sum()+1e-8))
                            loss_cs = flags_separation.sum()/((1 - repeat_flags).sum()+1e-8)
                        else:

                            loss_ca = 0
                            loss_cs = 0
                        loss = (
                            out.fvu
                            + self.cfg.auxk_alpha * out.auxk_loss
                            + out.multi_topk_fvu / 8
                        )
                        if target_norm is None:
                            loss_total = loss
                        else:
                            w = min(1.0,(self.global_step - self.cfg.concept_warmup) / self.cfg.concept_warmup)
                            loss_total = loss + w * (
                                self.cfg.lambda_ca * loss_ca +
                                self.cfg.lambda_cs * loss_cs
                            )

                        loss_total.div(acc_steps).backward()
                        # Update the did_fire mask
                        did_fire[name][out.latent_indices.flatten()] = True
                    torch.nn.utils.clip_grad_norm_(raw.parameters(), 1.0)

                # Check if we need to actually do a training step
                step, substep = divmod(self.global_step + 1, self.cfg.grad_acc_steps)
                if substep == 0:
                    if self.cfg.sae.normalize_decoder:
                        for sae in self.saes.values():
                            sae.remove_gradient_parallel_to_decoder_directions()

                    self.optimizer.step()
                    self.optimizer.zero_grad()
                    self.lr_scheduler.step()

                    with torch.no_grad():
                        # Update the dead feature mask
                        for name, counts in self.num_tokens_since_fired.items():
                            counts += num_tokens_in_step
                            counts[did_fire[name]] = 0
                    # Reset stats for this step
                    with torch.no_grad():
                        num_tokens_in_step = 0
                        for mask in did_fire.values():
                            mask.zero_()

                    if self.cfg.save_every > 0 and (step % self.cfg.save_every == 0):
                        self.save(step=step)

                self.global_step += 1
                pbar.update()
                pbar.set_postfix({
                    "total": f"{loss_total.item():.4f}",
                    "recon": f"{loss.item():.4f}",
                    "ca": f"{float(loss_ca):.4f}",
                    "cs": f"{float(loss_cs):.4f}"
                })
        self.save()
        pbar.close()

    def save(self, step: int | None = None):
        base_path = (
            f"{self.cfg.save_root}/{self.cfg.wandb_project}/{self.cfg.run_name}"
            if self.cfg.run_name
            else f"sae-ckpts/{self.cfg.wandb_project}/adv"
        )

        optimizer_step = (self.global_step + 1) // self.cfg.grad_acc_steps
        if step is None:
            step = optimizer_step

        path = f"{base_path}/step-{step:08d}"
        from pathlib import Path
        Path(path).mkdir(parents=True, exist_ok=True)

        print(f"Saving checkpoint to: {path}")

        for hook, sae in self.saes.items():
            assert isinstance(sae, Sae)
            sae.save_to_disk(f"{path}/{hook}")

        torch.save(self.lr_scheduler.state_dict(), f"{path}/lr_scheduler.pt")
        torch.save(self.optimizer.state_dict(), f"{path}/optimizer.pt")
        torch.save(
            {
                "global_step": self.global_step,
                "num_tokens_since_fired": self.num_tokens_since_fired,
                "optimizer_step": step,
            },
            f"{path}/state.pt",
        )
        self.cfg.save_json(f"{path}/config.json")
