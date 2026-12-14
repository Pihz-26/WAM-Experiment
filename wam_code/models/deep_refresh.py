"""Module 3: 4-Stream Hyper-Connection Action Query + Gated Cross-Attention Injection."""
from __future__ import annotations

import torch
import torch.nn as nn


class FourStreamDeepRefreshAdapter(nn.Module):
    """Maps external 10 Hz visual memory H_t into Qwen4 4-stream (4x2048) Layer-32 entry."""

    def __init__(
        self,
        num_queries: int = 16,
        hidden_size: int = 2048,
        hc_count: int = 4,
        mem_dim: int = 1024,
        num_heads: int = 8,
    ) -> None:
        super().__init__()
        self.num_queries = num_queries
        self.hidden_size = hidden_size
        self.hc_count = hc_count

        # Learnable base 4-stream queries + plan embedding projection
        self.base_queries = nn.Parameter(torch.randn(1, num_queries, hidden_size) * 0.02)
        self.plan_proj = nn.Linear(hidden_size, hidden_size)
        self.mem_kv_proj = nn.Linear(mem_dim, hidden_size)
        self.q_norm = nn.LayerNorm(hidden_size)
        self.kv_norm = nn.LayerNorm(hidden_size)
        self.cross_attn = nn.MultiheadAttention(hidden_size, num_heads=num_heads, batch_first=True)
        # Expand 2048 -> 4x2048 (matching Qwen4 hc_count=4)
        self.stream_expand = nn.Linear(hidden_size, hidden_size * hc_count)
        # Zero-init ONLY the scalar gate (NOT the branch weights!) so grad flows cleanly on step 1
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, plan_embed: torch.Tensor, h_mem: torch.Tensor) -> torch.Tensor:
        """Return (B, K_q, 4*2048) ready to enter Qwen4 Layer 32."""
        bsz = h_mem.shape[0]
        q0 = self.base_queries.expand(bsz, -1, -1) + self.plan_proj(plan_embed)
        kv = self.kv_norm(self.mem_kv_proj(h_mem))
        delta, _ = self.cross_attn(self.q_norm(q0), kv, kv, need_weights=False)
        q_fused = q0 + torch.tanh(self.gate) * delta
        # Residual 4-stream expansion: tile q0 cleanly + learned stream offset
        q_tiled = q0.repeat(1, 1, self.hc_count)
        return q_tiled + torch.tanh(self.gate) * self.stream_expand(delta)
