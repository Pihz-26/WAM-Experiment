"""Module 4: TTAC Delay-Prefix-Conditioned Flow Matching DiT Action Expert.

Supports 3 conditioning modes for clean ablation:
  - "concat" (default): [e_deep(16), proprio(1), h_mem(32)] concatenated into unified Cross-Attention
  - "adaln":            proprio + d_proprio + FM time t via shared AdaLN-Zero modulation; Cross-Attention over [e_deep, h_mem]
  - "alt_ca":           8-layer alternating Cross-Attention (odd blocks -> e_deep, even blocks -> h_mem; zero competition!)
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class DiTBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int = 8, use_adaln: bool = False) -> None:
        super().__init__()
        self.use_adaln = use_adaln
        self.n1 = nn.LayerNorm(dim, elementwise_affine=not use_adaln)
        self.sa = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.n2 = nn.LayerNorm(dim, elementwise_affine=not use_adaln)
        self.ca = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.n3 = nn.LayerNorm(dim, elementwise_affine=not use_adaln)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))
        if use_adaln:
            self.ada_lin = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 9))
            nn.init.zeros_(self.ada_lin[-1].weight)
            nn.init.zeros_(self.ada_lin[-1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor, ada_c: torch.Tensor | None = None) -> torch.Tensor:
        if self.use_adaln and ada_c is not None:
            s1, sc1, g1, s2, sc2, g2, s3, sc3, g3 = self.ada_lin(ada_c).chunk(9, dim=-1)
            h1 = _modulate(self.n1(x), s1, sc1)
            x = x + g1.unsqueeze(1) * self.sa(h1, h1, h1, need_weights=False)[0]
            h2 = _modulate(self.n2(x), s2, sc2)
            x = x + g2.unsqueeze(1) * self.ca(h2, cond, cond, need_weights=False)[0]
            h3 = _modulate(self.n3(x), s3, sc3)
            x = x + g3.unsqueeze(1) * self.ffn(h3)
            return x
        h = self.n1(x)
        x = x + self.sa(h, h, h, need_weights=False)[0]
        x = x + self.ca(self.n2(x), cond, cond, need_weights=False)[0]
        x = x + self.ffn(self.n3(x))
        return x


class FlowActionExpert(nn.Module):
    def __init__(
        self,
        action_dim: int = 7,
        horizon: int = 16,
        proprio_dim: int = 16,
        vlm_dim: int = 2048,
        mem_dim: int = 1024,
        dim: int = 768,
        depth: int = 8,
        use_direct_mem: bool = True,
        dit_mode: str = "concat",  # "concat" | "adaln" | "alt_ca"
    ) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.horizon = horizon
        self.use_direct_mem = use_direct_mem
        self.dit_mode = dit_mode
        use_adaln = (dit_mode == "adaln")

        self.action_in = nn.Linear(action_dim + 1, dim)
        self.pos_emb = nn.Parameter(torch.randn(1, horizon, dim) * 0.02)
        self.time_mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.vlm_proj = nn.Linear(vlm_dim, dim)
        self.mem_proj = nn.Linear(mem_dim, dim) if use_direct_mem else None
        self.proprio_proj = nn.Linear(proprio_dim * 2, dim)
        self.cond_norm = nn.LayerNorm(dim)
        self.mem_cond_norm = nn.LayerNorm(dim) if dit_mode == "alt_ca" else None
        self.blocks = nn.ModuleList([DiTBlock(dim, num_heads=8, use_adaln=use_adaln) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(dim)
        self.action_out = nn.Linear(dim, action_dim)
        self.dim = dim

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
        noisy_actions: torch.Tensor,
        prefix_mask: torch.Tensor,
        t: torch.Tensor,
        e_deep: torch.Tensor,
        proprio: torch.Tensor,
        d_proprio: torch.Tensor,
        h_mem: torch.Tensor | None = None,
    ) -> torch.Tensor:
        t_emb = self._sinusoidal_t(t)
        p_emb = self.proprio_proj(torch.cat([proprio, d_proprio], dim=-1))
        vlm_c = self.vlm_proj(e_deep)
        mem_c = self.mem_proj(h_mem) if (self.use_direct_mem and h_mem is not None and self.mem_proj is not None) else None

        x = self.action_in(torch.cat([noisy_actions, prefix_mask], dim=-1)) + self.pos_emb

        if self.dit_mode == "adaln":
            ada_c = t_emb + p_emb
            cond_list = [vlm_c] + ([mem_c] if mem_c is not None else [])
            cond = self.cond_norm(torch.cat(cond_list, dim=1))
            for blk in self.blocks:
                x = blk(x, cond, ada_c=ada_c)
        elif self.dit_mode == "alt_ca":
            x = x + t_emb.unsqueeze(1)
            cond_deep = self.cond_norm(torch.cat([vlm_c, p_emb.unsqueeze(1)], dim=1))
            cond_mem = self.mem_cond_norm(torch.cat([mem_c, p_emb.unsqueeze(1)], dim=1)) if mem_c is not None else cond_deep
            for i, blk in enumerate(self.blocks):
                x = blk(x, cond_deep if (i % 2 == 0) else cond_mem)
        else:
            x = x + t_emb.unsqueeze(1)
            cond_list = [vlm_c, p_emb.unsqueeze(1)] + ([mem_c] if mem_c is not None else [])
            cond = self.cond_norm(torch.cat(cond_list, dim=1))
            for blk in self.blocks:
                x = blk(x, cond)

        return self.action_out(self.out_norm(x))

    @torch.no_grad()
    def sample_chunk(
        self,
        e_deep: torch.Tensor,
        proprio: torch.Tensor,
        d_proprio: torch.Tensor,
        committed_prefix: torch.Tensor | None = None,
        h_mem: torch.Tensor | None = None,
        num_steps: int = 8,
    ) -> torch.Tensor:
        bsz = e_deep.shape[0]
        dev, dt = e_deep.device, e_deep.dtype
        x = torch.randn(bsz, self.horizon, self.action_dim, device=dev, dtype=dt)
        pmask = torch.zeros(bsz, self.horizon, 1, device=dev, dtype=dt)
        if committed_prefix is not None and committed_prefix.shape[1] > 0:
            d = committed_prefix.shape[1]
            x[:, :d, :] = committed_prefix
            pmask[:, :d, :] = 1.0
        step_dt = 1.0 / num_steps
        for k in range(num_steps):
            t = torch.full((bsz,), k * step_dt, device=dev, dtype=dt)
            v = self.forward_velocity(x, pmask, t, e_deep, proprio, d_proprio, h_mem)
            x = x + (1.0 - pmask) * v * step_dt
        return x
