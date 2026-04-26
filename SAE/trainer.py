# import debugpy

# # 查找一个未被占用的端口，例如 6789
# DEBUG_PORT = 12138
# debugpy.listen(("localhost", DEBUG_PORT))

# # 打印消息告知调试器已准备好
# print(f"Waiting for debugger to attach on port {DEBUG_PORT}...")

# # 暂停执行，等待调试器连接
# debugpy.wait_for_client()
# print("Debugger attached!")

import torch
from datasets import Dataset
from safetensors.torch import load_model
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import get_scheduler
from SAE.utils import geometric_median
import math
from .config import TrainConfig
from .sae import Sae

class SaeTrainer:
    def __init__(self, cfg: TrainConfig, dataset_dict: dict[str, Dataset]):
        self.cfg = cfg
        # Ensure hookpoints is a list[str], not a single string
        if isinstance(self.cfg.hookpoints, str):
            self.cfg.hookpoints = [self.cfg.hookpoints]

        self.dataset_dict = dataset_dict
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
        torch.set_float32_matmul_precision("high")

        num_sae_params = sum(
            p.numel() for s in self.saes.values() for p in s.parameters()
        )
        print(f"Number of SAE parameters: {num_sae_params:_}")

        device = torch.device(self.cfg.device)

        ref_hook = next(iter(self.dataset_dict.keys()))
        ref_ds = self.dataset_dict[ref_hook]

        batches_per_epoch = len(ref_ds) // self.batch_size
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

        for epoch in range(self.cfg.num_epochs):
            dataloaders = {
                hook: DataLoader(
                    ds,
                    batch_size=self.batch_size,
                    shuffle=True,
                    drop_last=True,
                    num_workers=self.cfg.num_workers,
                    persistent_workers=self.cfg.persistent_workers,
                    prefetch_factor=self.cfg.prefetch_factor,
                )
                for hook, ds in self.dataset_dict.items()
            }

            for batch_dict in zip(*dataloaders.values()):
                hidden_dict = {}
                for hook, batch in zip(dataloaders.keys(), batch_dict):
                    hidden_dict[hook] = batch["activations"]

                # Bookkeeping for dead feature detection
                num_tokens_in_step += self.increment_tokens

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

                    for chunk_hiddens in hiddens.chunk(self.cfg.micro_acc_steps):
                        chunk_hiddens = chunk_hiddens.to(device)

                        out = wrapped(
                            chunk_hiddens,
                            dead_mask=(
                                self.num_tokens_since_fired[name]
                                > self.cfg.dead_feature_threshold
                                if self.cfg.auxk_alpha > 0
                                else None
                            ),
                        )

                        loss = (
                            out.fvu
                            + self.cfg.auxk_alpha * out.auxk_loss
                            + out.multi_topk_fvu / 8
                        )

                        loss.div(acc_steps).backward()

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
                    "loss": f"{loss.item():.4f}",
                    "fvu": f"{out.fvu.item():.4f}",
                    "auxk": f"{out.auxk_loss.item():.4f}",
                    "multi": f"{out.multi_topk_fvu.item():.4f}",
                })

        self.save()
        pbar.close()

    def save(self, step: int | None = None):
        base_path = (
            f"{self.cfg.save_root}/{self.cfg.wandb_project}/{self.cfg.run_name}"
            if self.cfg.run_name
            else f"sae-ckpts/{self.cfg.wandb_project}"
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
