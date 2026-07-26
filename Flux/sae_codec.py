"""Shared SAE encoder/decoder for FLUX analysis tools.

The checkpoint mode remains the default. Callers that must match SD1.4
fine-tuning can explicitly request per-token ``patch_topk``; SD's
``Sae.load_from_disk`` disables batch/sample TopK after loading.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file


class SaeCodec:
    def __init__(
        self,
        sae_dir: Path,
        device: torch.device,
        dtype: torch.dtype,
        decoder: bool = True,
        sparsity_mode: str = "checkpoint",
    ):
        sae_dir = Path(sae_dir)
        cfg = json.loads((sae_dir / "cfg.json").read_text(encoding="utf-8"))
        state = load_file(str(sae_dir / "sae.safetensors"), device="cpu")

        self.d_in = int(cfg["d_in"])
        self.k = int(cfg.get("k", 32))
        checkpoint_batch_topk = bool(cfg.get("batch_topk", False))
        checkpoint_sample_topk = bool(cfg.get("sample_topk", False))
        self.checkpoint_sparsity_mode = (
            "batch_topk"
            if checkpoint_batch_topk
            else "sample_topk"
            if checkpoint_sample_topk
            else "patch_topk"
        )
        if sparsity_mode not in {
            "checkpoint", "batch_topk", "sample_topk", "patch_topk"
        }:
            raise ValueError(f"Unknown sparsity_mode={sparsity_mode!r}")
        effective_mode = (
            self.checkpoint_sparsity_mode
            if sparsity_mode == "checkpoint"
            else sparsity_mode
        )
        self.batch_topk = effective_mode == "batch_topk"
        self.sample_topk = effective_mode == "sample_topk"
        if self.batch_topk and self.sample_topk:
            raise ValueError("SAE checkpoint cannot enable batch_topk and sample_topk together")
        self.input_unit_norm = bool(cfg.get("input_unit_norm", False))
        self.num_latents = int(
            cfg.get("num_latents")
            or self.d_in * int(cfg.get("expansion_factor", 1))
        )
        self.device = torch.device(device)
        self.dtype = dtype
        self.encoder_weight = state["encoder.weight"].to(device=self.device, dtype=dtype)
        self.encoder_bias = state["encoder.bias"].to(device=self.device, dtype=dtype)
        self.b_dec = state["b_dec"].to(device=self.device, dtype=dtype)
        self.W_dec = (
            state["W_dec"].to(device=self.device, dtype=dtype)
            if decoder and "W_dec" in state
            else None
        )

    @property
    def sparsity_mode(self) -> str:
        if self.batch_topk:
            return "batch_topk"
        if self.sample_topk:
            return "sample_topk"
        return "patch_topk"

    def preprocess_input(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        if x.ndim != 3:
            raise ValueError(f"Expected SAE input [B, tokens, d_in], got {tuple(x.shape)}")
        batch_size, sample_size, emb_size = x.shape
        if emb_size != self.d_in:
            raise ValueError(f"Expected SAE d_in={self.d_in}, got {emb_size}")
        x_flat = x.to(device=self.device, dtype=self.dtype).reshape(-1, emb_size)
        if self.input_unit_norm:
            x_flat = x_flat - x_flat.mean(dim=-1, keepdim=True)
            x_flat = x_flat / (x_flat.std(dim=-1, keepdim=True) + 1e-5)
        return x_flat, batch_size, sample_size

    def pre_acts(self, x: torch.Tensor) -> torch.Tensor:
        x_flat, batch_size, sample_size = self.preprocess_input(x)
        pre = F.relu(
            F.linear(x_flat - self.b_dec, self.encoder_weight, self.encoder_bias)
        )
        return pre.reshape(batch_size, sample_size, self.num_latents)

    def _select_sparse(
        self,
        pre: torch.Tensor,
        batch_size: int,
        sample_size: int,
    ) -> torch.Tensor:
        flat = pre.reshape(batch_size * sample_size, self.num_latents)
        if self.batch_topk:
            # Match SAE.sae.Sae.select_topk exactly: keep k activations per
            # token on average, but let every token/feature compete globally.
            flattened = flat.flatten()
            total_k = min(self.k * flat.shape[0], flattened.numel())
            top_acts, top_indices = flattened.topk(total_k, sorted=False)
            sparse = torch.zeros_like(flattened).scatter(0, top_indices, top_acts)
            return sparse.reshape(batch_size, sample_size, self.num_latents).float()

        if self.sample_topk:
            per_sample = flat.reshape(batch_size, sample_size * self.num_latents)
            k = min(self.k, per_sample.shape[1])
            top_acts, top_indices = per_sample.topk(k, dim=1, sorted=False)
            sparse = torch.zeros_like(per_sample).scatter(1, top_indices, top_acts)
            return sparse.reshape(batch_size, sample_size, self.num_latents).float()

        k = min(self.k, self.num_latents)
        top_acts, top_indices = flat.topk(k, dim=1, sorted=False)
        sparse = torch.zeros(
            flat.shape,
            device=flat.device,
            dtype=torch.float32,
        ).scatter(1, top_indices, top_acts.float())
        return sparse.reshape(batch_size, sample_size, self.num_latents)

    def encode_sparse(self, x: torch.Tensor) -> torch.Tensor:
        pre = self.pre_acts(x)
        return self._select_sparse(pre, pre.shape[0], pre.shape[1])

    def encode_pre_acts(self, x: torch.Tensor) -> torch.Tensor:
        return self.pre_acts(x)

    def encode_dense(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.W_dec is None:
            raise RuntimeError("Decoder weights were not loaded")
        z = self.encode_sparse(x)
        recon = self.decode_dense(z)
        return z, recon

    def decode_dense(self, z: torch.Tensor) -> torch.Tensor:
        if self.W_dec is None:
            raise RuntimeError("Decoder weights were not loaded")
        if z.ndim != 3 or z.shape[-1] != self.num_latents:
            raise ValueError(
                f"Expected SAE latents [B, tokens, {self.num_latents}], got {tuple(z.shape)}"
            )
        batch_size, sample_size, _ = z.shape
        recon = z.reshape(-1, self.num_latents).to(self.dtype) @ self.W_dec
        recon = recon + self.b_dec
        return recon.reshape(batch_size, sample_size, self.d_in)


# Older FLUX scripts used this name. Keep one implementation behind both APIs.
SaeEncoder = SaeCodec
