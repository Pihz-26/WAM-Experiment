"""Route 2-H10: 10-Layer Flow Matching DiT 1-to-1 Aligned with Qwen4-35B 10 QSA Layers."""
from __future__ import annotations

import math
import torch
import torch.nn as nn


class DiTBlockR2(nn.Module):
    def __init__(self, dim: int, num_heads: int = 8) -> None:
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.sa = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.n2 = nn.LayerNorm(dim)
        self.ca = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.n3 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))

    def forward(self, x: torch.Tensor, cond: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.n1(x)
        x = x + self.sa(h, h, h, need_weights=False)[0]
        x = x + self.ca(self.n2(x), cond, cond, key_padding_mask=key_padding_mask, need_weights=False)[0]
        x = x + self.ffn(self.n3(x))
        return x


class LayerAlignedFlowExpert(nn.Module):
    """10-layer DiT where Block l (0..9) reads Qwen4 QSA layer l (3,7,...,39) + live 32-slot spatial H_t."""

    def __init__(
        self,
        action_dim: int = 7,
        horizon: int = 16,
        proprio_dim: int = 16,
        vlm_dim: int = 2048,
        mem_dim: int = 1024,
        dim: int = 768,
        depth: int = 10,
    ) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.horizon = horizon
        self.depth = depth
        self.dim = dim

        self.action_in = nn.Linear(action_dim + 1, dim)
        self.pos_emb = nn.Parameter(torch.randn(1, horizon, dim) * 0.02)
        self.time_mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        # Shared semantic adapter + lightweight layer-index embedding
        self.sem_proj = nn.Linear(vlm_dim, dim)
        self.sem_layer_emb = nn.Embedding(depth, dim)
        self.mem_proj = nn.Linear(mem_dim, dim)
        self.proprio_proj = nn.Linear(proprio_dim * 2, dim)
        self.cond_norm = nn.LayerNorm(dim)
        self.blocks = nn.ModuleList([DiTBlockR2(dim, num_heads=8) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(dim)
        self.action_out = nn.Linear(dim, action_dim)

    def _sinusoidal_t(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.time_mlp(emb.to(self.action_in.weight.dtype))

    def forward_velocity(
        self,
        noisy_actions: torch.Tensor,   # (B, 16, 7)
        prefix_mask: torch.Tensor,     # (B, 16, 1)
        t: torch.Tensor,               # (B,)
        sem_10l: torch.Tensor,         # (B, 10, L, 2048)
        sem_pad_mask: torch.Tensor,    # (B, L) True = padded/ignored
        proprio: torch.Tensor,         # (B, 16)
        d_proprio: torch.Tensor,       # (B, 16)
        h_mem: torch.Tensor,           # (B, 32, 1024)
    ) -> torch.Tensor:
        bsz = noisy_actions.shape[0]
        p_emb = self.proprio_proj(torch.cat([proprio, d_proprio], dim=-1)).unsqueeze(1)  # (B, 1, dim)
        mem_c = self.mem_proj(h_mem)                                                      # (B, 32, dim)
        non_sem_pad = torch.zeros((bsz, 1 + h_mem.shape[1]), device=sem_pad_mask.device, dtype=torch.bool)
        full_pad = torch.cat([sem_pad_mask, non_sem_pad], dim=1)                          # (B, L + 33)

        x = self.action_in(torch.cat([noisy_actions, prefix_mask], dim=-1)) + self.pos_emb
        x = x + self._sinusoidal_t(t).unsqueeze(1)

        for l_idx, blk in enumerate(self.blocks):
            sem_c = self.sem_proj(sem_10l[:, l_idx]) + self.sem_layer_emb.weight[l_idx]
            cond_l = self.cond_norm(torch.cat([sem_c, p_emb, mem_c], dim=1))
            x = blk(x, cond_l, key_padding_mask=full_pad)
        return self.action_out(self.out_norm(x))

    @torch.no_grad()
    def sample_chunk(
        self,
        sem_10l: torch.Tensor,
        sem_pad_mask: torch.Tensor,
        proprio: torch.Tensor,
        d_proprio: torch.Tensor,
        h_mem: torch.Tensor,
        num_steps: int = 8,
    ) -> torch.Tensor:
        bsz = sem_10l.shape[0]
        dev, dt = sem_10l.device, sem_10l.dtype
        x = torch.randn(bsz, self.horizon, self.action_dim, device=dev, dtype=dt)
        pmask = torch.zeros(bsz, self.horizon, 1, device=dev, dtype=dt)
        step_dt = 1.0 / num_steps
        for k in range(num_steps):
            t = torch.full((bsz,), k * step_dt, device=dev, dtype=dt)
            v = self.forward_velocity(x, pmask, t, sem_10l, sem_pad_mask, proprio, d_proprio, h_mem)
            x = x + (1.0 - pmask) * v * step_dt
        return x
