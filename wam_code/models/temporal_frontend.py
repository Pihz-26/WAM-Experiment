"""Module 1: 10 Hz Dual-Cue External Visual Memory.

Supports:
  - Native 16x16 (256 patches/cam) or pooled 8x8 (64 patches/cam) DINOv3-ViT-B/16 features
  - Explicit 2D spatial positional encoding
  - Patch Correspondence Matching (current F_t + expected 2D shift (du, dv)
    + aligned residual + match confidence), plus direct_diff / current_only for ablation
  - Spatially-Anchored 4x4+4x4=32 Memory Slots (16 agentview + 16 wrist disjoint spatial
    windows; EEF fused residually without competing in visual attention) to prevent slot
    collapse and main-camera suppression, plus legacy free_perceiver for ablation.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel


class CanonicalEmbodimentEncoder(nn.Module):
    """Encodes per-EEF canonical state (B, N_arms, 16) + valid_mask (B, N_arms, 16) -> (B, N_arms, dim)."""

    def __init__(self, state_dim: int = 16, out_dim: int = 1024, max_arms: int = 4) -> None:
        super().__init__()
        self.arm_role_emb = nn.Embedding(max_arms, out_dim)
        self.mlp = nn.Sequential(
            nn.Linear(state_dim * 2, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(
        self,
        eef_state: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        arm_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if eef_state.ndim == 2:
            eef_state = eef_state.unsqueeze(1)
        bsz, n_arms, _ = eef_state.shape
        if valid_mask is None:
            valid_mask = torch.ones_like(eef_state)
        elif valid_mask.ndim == 2:
            valid_mask = valid_mask.unsqueeze(1)
        if arm_ids is None:
            arm_ids = torch.arange(n_arms, device=eef_state.device).unsqueeze(0).expand(bsz, -1)
        masked_state = eef_state * valid_mask
        tok = self.mlp(torch.cat([masked_state, valid_mask], dim=-1))
        return tok + self.arm_role_emb(arm_ids)


class PatchCorrespondenceChangeEncoder(nn.Module):
    """Computes dense patch correspondence between F_t and F_{t-1} on a GxG spatial grid."""

    def __init__(self, v_dim: int = 768, out_dim: int = 1024, grid_size: int = 16, use_dustbin: bool = False) -> None:
        super().__init__()
        self.grid_size = grid_size
        self.use_dustbin = use_dustbin
        self.scale = 1.0 / math.sqrt(v_dim)
        if use_dustbin:
            # Learnable Dustbin / Register sink logit (like SuperGlue/VGGT) to absorb unmatched/occluded patches
            self.dustbin_logit = nn.Parameter(torch.tensor(6.0))
        ys, xs = torch.meshgrid(
            torch.linspace(-1.0, 1.0, grid_size),
            torch.linspace(-1.0, 1.0, grid_size),
            indexing="ij",
        )
        coords = torch.stack([xs.reshape(-1), ys.reshape(-1)], dim=-1)  # (G*G, 2)
        self.register_buffer("grid_coords", coords, persistent=False)
        self.proj = nn.Sequential(
            nn.Linear(v_dim * 2 + 3, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, f_t: torch.Tensor, f_prev: torch.Tensor | None) -> torch.Tensor:
        bsz, n_tok, _ = f_t.shape
        if f_prev is None:
            zeros_res = torch.zeros_like(f_t)
            zeros_flow = torch.zeros((bsz, n_tok, 3), device=f_t.device, dtype=f_t.dtype)
            return self.proj(torch.cat([f_t, zeros_res, zeros_flow], dim=-1))

        q = F.normalize(f_t.float(), dim=-1)
        k = F.normalize(f_prev.float(), dim=-1)
        sim = torch.bmm(q, k.transpose(1, 2)) * 12.0
        coords = self.grid_coords.to(device=f_t.device, dtype=torch.float32)

        if self.use_dustbin:
            # Append 1 learnable Dustbin/Register sink column so unmatched/occluded regions dump weight into the sink
            dust = self.dustbin_logit.float().view(1, 1, 1).expand(bsz, n_tok, 1)
            attn_full = torch.softmax(torch.cat([sim, dust], dim=-1), dim=-1)  # (B, N, N+1)
            attn = attn_full[:, :, :-1]                                         # (B, N, N), row-sum = 1 - p_dust
            p_match = attn.sum(dim=-1, keepdim=True)                            # (B, N, 1) true match probability!
            # Normalize matched weights only over valid matches; scale shift & aligned_prev by p_match so unmatched -> 0 shift
            aligned_prev = torch.bmm(attn.to(f_prev.dtype), f_prev)
            residual = f_t - aligned_prev
            matched_coords = torch.matmul(attn, coords) + (1.0 - p_match) * coords.unsqueeze(0)
            shift = (matched_coords - coords.unsqueeze(0)).to(f_t.dtype)
            conf = p_match.to(f_t.dtype)
        else:
            attn = torch.softmax(sim, dim=-1)
            aligned_prev = torch.bmm(attn.to(f_prev.dtype), f_prev)
            residual = f_t - aligned_prev
            matched_coords = torch.matmul(attn, coords)
            shift = (matched_coords - coords.unsqueeze(0)).to(f_t.dtype)
            conf = sim.max(dim=-1, keepdim=True).values.div(12.0).clamp(0.0, 1.0).to(f_t.dtype)

        return self.proj(torch.cat([f_t, residual, shift, conf], dim=-1))


class DualCueTemporalFrontend(nn.Module):
    def __init__(
        self,
        dinov3_path: str = "/lfs2/users/hzpi/models/dinov3-vitb16",
        state_dim: int = 16,
        num_mem_slots: int = 32,
        mem_dim: int = 1024,
        freeze_vision: bool = True,
        change_mode: str = "correspondence",  # "correspondence" | "direct_diff" | "current_only"
        grid_size: int = 8,                   # 8 (legacy) or 16 (native DINOv3)
        memory_mode: str = "free_perceiver",  # "free_perceiver" | "spatial_anchored"
        use_dustbin: bool = False,
    ) -> None:
        super().__init__()
        self.vision = AutoModel.from_pretrained(dinov3_path, dtype=torch.bfloat16)
        if freeze_vision:
            for p in self.vision.parameters():
                p.requires_grad = False
            self.vision.eval()

        v_dim = int(self.vision.config.hidden_size)
        self.num_mem_slots = num_mem_slots
        self.mem_dim = mem_dim
        self.change_mode = change_mode
        self.grid_size = grid_size
        self.memory_mode = memory_mode
        if memory_mode == "spatial_anchored":
            assert num_mem_slots == 32 and grid_size in (8, 16), "spatial_anchored requires 32 slots (4x4x2) and grid 8 or 16"

        self.agent_corr = PatchCorrespondenceChangeEncoder(v_dim, mem_dim, grid_size=grid_size, use_dustbin=use_dustbin)
        self.wrist_corr = PatchCorrespondenceChangeEncoder(v_dim, mem_dim, grid_size=grid_size, use_dustbin=use_dustbin)
        self.direct_proj = nn.Sequential(
            nn.Linear(v_dim * 2, mem_dim),
            nn.LayerNorm(mem_dim),
            nn.GELU(),
            nn.Linear(mem_dim, mem_dim),
        )
        self.cam_emb = nn.Embedding(2, mem_dim)
        self.pos_emb_2d = nn.Parameter(torch.randn(1, grid_size * grid_size, mem_dim) * 0.02)
        self.embodiment_enc = CanonicalEmbodimentEncoder(state_dim=state_dim, out_dim=mem_dim)

        self.init_mem = nn.Parameter(torch.randn(1, num_mem_slots, mem_dim) * 0.02)
        self.perceiver_attn = nn.MultiheadAttention(mem_dim, num_heads=8, batch_first=True)
        self.mem_norm = nn.LayerNorm(mem_dim)
        self.kv_norm = nn.LayerNorm(mem_dim)
        self.mem_gate = nn.Linear(mem_dim * 2, mem_dim)
        self.mem_ffn = nn.Sequential(
            nn.LayerNorm(mem_dim),
            nn.Linear(mem_dim, mem_dim * 2),
            nn.GELU(),
            nn.Linear(mem_dim * 2, mem_dim),
        )

        self.phys_head = nn.Linear(mem_dim, 5)
        self.anomaly_head = nn.Linear(mem_dim, 1)

    @torch.no_grad()
    def encode_dual_cameras(self, agent_rgb: torch.Tensor, wrist_rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = agent_rgb.shape[0]
        imgs = torch.cat([agent_rgb, wrist_rgb], dim=0)
        out = self.vision(pixel_values=imgs).last_hidden_state[:, 5:, :]  # (2B, 256, 768)
        if self.grid_size == 8:
            patches = out.view(2 * bsz, 16, 16, -1).permute(0, 3, 1, 2)
            out = F.avg_pool2d(patches, kernel_size=2, stride=2).flatten(2).transpose(1, 2)
        return out[:bsz], out[bsz:]

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, None]:
        return self.init_mem.to(device=device, dtype=dtype).expand(batch_size, -1, -1).clone(), None

    def _partition_4x4(self, tok: torch.Tensor) -> torch.Tensor:
        """Partition (B, G*G, D) into 16 disjoint local windows -> (B*16, (G/4)^2, D)."""
        bsz, _, dim = tok.shape
        g = self.grid_size
        w = g // 4
        x = tok.view(bsz, 4, w, 4, w, dim).permute(0, 1, 3, 2, 4, 5).contiguous()
        return x.view(bsz * 16, w * w, dim)

    def update_memory_step(
        self,
        h_prev: torch.Tensor,
        fa_t: torch.Tensor,
        fw_t: torch.Tensor,
        st_t: torch.Tensor,
        fa_p: torch.Tensor | None,
        fw_p: torch.Tensor | None,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz = fa_t.shape[0]
        pos2d = self.pos_emb_2d.to(device=fa_t.device, dtype=fa_t.dtype)
        if self.change_mode == "correspondence":
            tok_a = self.agent_corr(fa_t, fa_p) + self.cam_emb.weight[0] + pos2d
            tok_w = self.wrist_corr(fw_t, fw_p) + self.cam_emb.weight[1] + pos2d
        elif self.change_mode == "direct_diff":
            dfa = torch.zeros_like(fa_t) if fa_p is None else (fa_t - fa_p)
            dfw = torch.zeros_like(fw_t) if fw_p is None else (fw_t - fw_p)
            tok_a = self.direct_proj(torch.cat([fa_t, dfa], dim=-1)) + self.cam_emb.weight[0] + pos2d
            tok_w = self.direct_proj(torch.cat([fw_t, dfw], dim=-1)) + self.cam_emb.weight[1] + pos2d
        else:
            tok_a = self.direct_proj(torch.cat([fa_t, torch.zeros_like(fa_t)], dim=-1)) + self.cam_emb.weight[0] + pos2d
            tok_w = self.direct_proj(torch.cat([fw_t, torch.zeros_like(fw_t)], dim=-1)) + self.cam_emb.weight[1] + pos2d

        emb_tok = self.embodiment_enc(st_t, valid_mask)  # (B, N_arms, D)

        if self.memory_mode == "spatial_anchored":
            # 16 agentview 4x4 slots + 16 wrist 4x4 slots, each attending strictly to its own disjoint spatial window
            win_a = self._partition_4x4(self.kv_norm(tok_a))  # (B*16, w^2, D)
            win_w = self._partition_4x4(self.kv_norm(tok_w))  # (B*16, w^2, D)
            kv_all = torch.cat([win_a, win_w], dim=0)         # (B*32, w^2, D)
            q_a = self.mem_norm(h_prev[:, :16, :]).reshape(bsz * 16, 1, self.mem_dim)
            q_w = self.mem_norm(h_prev[:, 16:, :]).reshape(bsz * 16, 1, self.mem_dim)
            q_all = torch.cat([q_a, q_w], dim=0)              # (B*32, 1, D)
            upd_all, _ = self.perceiver_attn(q_all, kv_all, kv_all, need_weights=False)
            upd_a = upd_all[: bsz * 16].view(bsz, 16, self.mem_dim)
            upd_w = upd_all[bsz * 16 :].view(bsz, 16, self.mem_dim)
            # Residual EEF conditioning (does NOT compete with visual patches in attention!)
            emb_cond = emb_tok.mean(dim=1, keepdim=True)      # (B, 1, D)
            upd = torch.cat([upd_a, upd_w], dim=1) + 0.25 * emb_cond
        else:
            kv_tokens = torch.cat([tok_a, tok_w, emb_tok], dim=1)
            upd, _ = self.perceiver_attn(self.mem_norm(h_prev), kv_tokens, kv_tokens, need_weights=False)

        gate = torch.sigmoid(self.mem_gate(torch.cat([h_prev, upd], dim=-1)))
        h_t = (1.0 - gate) * h_prev + gate * upd
        h_t = h_t + self.mem_ffn(h_t)
        return h_t

    def step(
        self,
        agent_rgb: torch.Tensor,
        wrist_rgb: torch.Tensor,
        eef_state: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        h_prev: torch.Tensor | None = None,
        f_prev: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> dict[str, object]:
        bsz = agent_rgb.shape[0]
        if h_prev is None:
            h_prev, _ = self.init_state(bsz, agent_rgb.device, agent_rgb.dtype)
        fa_t, fw_t = self.encode_dual_cameras(agent_rgb, wrist_rgb)
        fa_p, fw_p = (None, None) if f_prev is None else f_prev
        h_t = self.update_memory_step(h_prev, fa_t, fw_t, eef_state, fa_p, fw_p, valid_mask)
        pooled = h_t.mean(dim=1)
        return {
            "h_t": h_t,
            "f_t": (fa_t.detach(), fw_t.detach()),
            "phys_pred": self.phys_head(pooled),
            "anomaly_logit": self.anomaly_head(pooled).squeeze(-1),
        }
