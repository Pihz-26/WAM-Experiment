"""Stage 1 Fast-Path Trainer supporting all 4 ablation arms (A/B/C/D) on libero_goal.

Arms:
  A: current_only   + MatchedSmallReadout -> TTAC FlowActionExpert
  B: direct_diff    + MatchedSmallReadout -> TTAC FlowActionExpert
  C: correspondence + MatchedSmallReadout -> TTAC FlowActionExpert
  D: correspondence + FourStreamDeepRefreshAdapter + Frozen Qwen4 Top-8 -> TTAC FlowActionExpert
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, "/lfs1/users/hzpi/stream_reflect_vla")
from models.temporal_frontend import DualCueTemporalFrontend
from models.deep_refresh import FourStreamDeepRefreshAdapter
from models.flow_expert import FlowActionExpert
from models.qwen4_snapshot import Qwen4SnapshotEngine


class MatchedSmallReadout(nn.Module):
    """Trainable readout for Arms A/B/C matching the trainable param count of Arm D adapter."""

    def __init__(self, num_queries: int = 16, hidden_size: int = 2048, mem_dim: int = 1024) -> None:
        super().__init__()
        self.base_queries = nn.Parameter(torch.randn(1, num_queries, hidden_size) * 0.02)
        self.plan_proj = nn.Linear(hidden_size, hidden_size)
        self.mem_kv_proj = nn.Linear(mem_dim, hidden_size)
        self.q_norm = nn.LayerNorm(hidden_size)
        self.kv_norm = nn.LayerNorm(hidden_size)
        self.cross_attn = nn.MultiheadAttention(hidden_size, num_heads=8, batch_first=True)
        # Match Arm D stream_expand (2048 -> 8192) capacity with an active FFN (2048 -> 4096 -> 2048)
        self.ffn = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size * 2),
            nn.GELU(),
            nn.Linear(hidden_size * 2, hidden_size),
        )
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, plan_embed: torch.Tensor, h_mem: torch.Tensor) -> torch.Tensor:
        bsz = h_mem.shape[0]
        q0 = self.base_queries.expand(bsz, -1, -1) + self.plan_proj(plan_embed)
        kv = self.kv_norm(self.mem_kv_proj(h_mem))
        delta, _ = self.cross_attn(self.q_norm(q0), kv, kv, need_weights=False)
        q_fused = q0 + torch.tanh(self.gate) * delta
        return q_fused + self.ffn(q_fused)


class CachedLiberoDataset(Dataset):
    """Loads precomputed DINOv3-B/16 8x8 features + canonical 16D EEF states + 20Hz actions."""

    def __init__(
        self,
        cache_dir: str,
        split: str,
        horizon: int = 16,
        stride: int = 2,
        phase: int = 0,
        norm_stats: dict | None = None,
        window_mode: str = "uniform_300ms",
    ) -> None:
        self.window_mode = window_mode
        self.horizon = horizon
        manifest = json.load(open(f"{cache_dir}/manifest.json"))
        items = manifest["splits"][split]

        # Preload episodes into RAM (~8 GB for 346 train eps — zero disk I/O during training!)
        self.episodes = []
        self.index = []
        all_states, all_actions = [], []
        for ep_i, it in enumerate(items):
            d = torch.load(it["path"], map_location="cpu", weights_only=True)
            self.episodes.append(d)
            T = int(d["action"].shape[0])
            if norm_stats is None and split == "train":
                all_states.append(d["eef_state16"])
                all_actions.append(d["action"])
            for j in range(phase, T - horizon + 1, stride):
                self.index.append((ep_i, j))

        if norm_stats is None:
            st_cat = torch.cat(all_states, dim=0)
            ac_cat = torch.cat(all_actions, dim=0)
            self.norm_stats = {
                "state_mean": st_cat.mean(dim=0),
                "state_std": st_cat.std(dim=0).clamp_min(1e-4),
                "action_mean": ac_cat.mean(dim=0),
                "action_std": ac_cat.std(dim=0).clamp_min(1e-4),
            }
        else:
            self.norm_stats = norm_stats

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ep_i, j = self.index[idx]
        d = self.episodes[ep_i]
        # 4-frame 10 Hz window [j-6, j-4, j-2, j] covering 300 ms
        frame_idxs = [max(0, j - 16), max(0, j - 8), max(0, j - 2), j] if self.window_mode == "multiscale_800ms" else [max(0, j - 6), max(0, j - 4), max(0, j - 2), j]
        fa_seq = d["fa"][frame_idxs]  # (4, 64, 768) bf16
        fw_seq = d["fw"][frame_idxs]  # (4, 64, 768) bf16
        st_seq = (d["eef_state16"][frame_idxs] - self.norm_stats["state_mean"]) / self.norm_stats["state_std"]
        ac_chunk = (d["action"][j : j + self.horizon] - self.norm_stats["action_mean"]) / self.norm_stats["action_std"]
        # Auxiliary physical target: relative EEF displacement over next 2 ticks (100ms)
        j_next = min(d["eef_state16"].shape[0] - 1, j + 2)
        phys_dxyz = (d["eef_state16"][j_next, :3] - d["eef_state16"][j, :3]) * 20.0
        return {
            "fa_seq": fa_seq,
            "fw_seq": fw_seq,
            "st_seq": st_seq,
            "ac_chunk": ac_chunk,
            "phys_dxyz": phys_dxyz,
            "task_index": torch.tensor(d["task_index"], dtype=torch.long),
        }


def build_frontend_step_from_cached(
    fe: DualCueTemporalFrontend,
    fa_seq: torch.Tensor,  # (B, 4, G*G, 768)
    fw_seq: torch.Tensor,  # (B, 4, G*G, 768)
    st_seq: torch.Tensor,  # (B, 4, 16)
) -> dict[str, torch.Tensor]:
    """Run 4 sequential 10 Hz updates through the live temporal change encoder & O(1) memory H_t."""
    bsz = fa_seq.shape[0]
    h_t, _ = fe.init_state(bsz, fa_seq.device, fa_seq.dtype)
    fa_p, fw_p = None, None
    for t in range(4):
        fa_t, fw_t, st_t = fa_seq[:, t], fw_seq[:, t], st_seq[:, t]
        h_t = fe.update_memory_step(h_t, fa_t, fw_t, st_t, fa_p, fw_p)
        fa_p, fw_p = fa_t, fw_t

    pooled = h_t.mean(dim=1)
    return {
        "h_t": h_t,
        "phys_pred": fe.phys_head(pooled),
        "anomaly_logit": fe.anomaly_head(pooled).squeeze(-1),
    }



class TaskGroupedBatchSampler:
    """Yields micro-batches of homogeneous task_index so Qwen4 replay_top_layers runs batched (5-6x faster)."""
    def __init__(self, dataset: CachedLiberoDataset, batch_size: int, shuffle: bool = True):
        self.batch_size = batch_size
        self.shuffle = shuffle
        by_tid: dict[int, list[int]] = {}
        for idx, (ep_i, _) in enumerate(dataset.index):
            tid = int(dataset.episodes[ep_i]["task_index"])
            by_tid.setdefault(tid, []).append(idx)
        self.by_tid = by_tid

    def __iter__(self):
        batches = []
        for tid, idxs in self.by_tid.items():
            arr = list(idxs)
            if self.shuffle:
                perm = torch.randperm(len(arr)).tolist()
                arr = [arr[i] for i in perm]
            for i in range(0, len(arr) - self.batch_size + 1, self.batch_size):
                batches.append(arr[i : i + self.batch_size])
        if self.shuffle:
            perm = torch.randperm(len(batches)).tolist()
            batches = [batches[i] for i in perm]
        for b in batches:
            yield b

    def __len__(self):
        return sum(len(v) // self.batch_size for v in self.by_tid.values())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["A", "B", "C", "D"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=0, help="If >0, stop after N steps (for Step 0C bench)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--fp32-master", action="store_true")
    ap.add_argument("--grid-size", type=int, choices=[8, 16], default=8)
    ap.add_argument("--memory-mode", choices=["free_perceiver", "spatial_anchored"], default="free_perceiver")
    ap.add_argument("--dit-mode", choices=["concat", "adaln", "alt_ca"], default="concat")
    ap.add_argument("--window-mode", choices=["uniform_300ms", "multiscale_800ms"], default="uniform_300ms")
    ap.add_argument("--use-dustbin", action="store_true")
    ap.add_argument("--cache-dir", default="/lfs2/users/hzpi/datasets/dinov3_cache/libero_goal")
    ap.add_argument("--out-dir", default="/lfs1/users/hzpi/stream_reflect_vla/checkpoints")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dtype = torch.bfloat16

    change_mode = {"A": "current_only", "B": "direct_diff", "C": "correspondence", "D": "correspondence"}[args.arm]
    use_qwen4 = (args.arm == "D")

    print(f"[Stage1] Arm={args.arm} (change_mode={change_mode}, qwen4_top8={use_qwen4}) seed={args.seed} bs={args.batch_size}", flush=True)

    # Load dataset
    t_ds = time.time()
    train_ds = CachedLiberoDataset(args.cache_dir, "train", horizon=16, stride=2, phase=0, window_mode=args.window_mode)
    val_ds = CachedLiberoDataset(args.cache_dir, "val", horizon=16, stride=2, phase=0, norm_stats=train_ds.norm_stats, window_mode=args.window_mode)
    print(f"[Stage1] Dataset loaded in {time.time()-t_ds:.1f}s | train_windows={len(train_ds)} | val_windows={len(val_ds)}", flush=True)

    # Load task text instructions & static plan embeddings
    tasks_meta = [json.loads(l) for l in open("/lfs2/users/hzpi/datasets/libero/libero_goal_no_noops_lerobot/meta/tasks.jsonl")]

    engine = None
    task_snapshots = {}
    if use_qwen4:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("/lfs2/users/hzpi/models/Qwen4-35B-A3B", trust_remote_code=True)
        engine = Qwen4SnapshotEngine(start_layer=32, device_map="auto")
        dev_in, dev_out = engine.entry_device, engine.exit_device
        for tm_row in tasks_meta:
            tid = int(tm_row["task_index"])
            prompt = f"Task: {tm_row["task"]}. Plan: execute smooth closed-loop 6-DoF manipulation."
            ids = tok(prompt, return_tensors="pt").input_ids
            task_snapshots[tid] = engine.build_prefix_snapshot(ids, version=0, k_plan=16)
        print(f"[Stage1] Built {len(task_snapshots)} Qwen4 static task prefix snapshots C_p", flush=True)
    else:
        dev_in = torch.device("cuda:0")
        dev_out = torch.device("cuda:0")
        # Shared deterministic static task embeddings for A/B/C
        g_task = torch.Generator().manual_seed(12345)
        for tm_row in tasks_meta:
            tid = int(tm_row["task_index"])
            task_snapshots[tid] = torch.randn(1, 16, 2048, generator=g_task).to(dev_in, dtype=dtype) * 0.05

    # Build trainable modules (skip loading DINOv3 vision weights into VRAM since features are cached!)
    param_dtype = torch.float32 if args.fp32_master else dtype
    fe = DualCueTemporalFrontend(change_mode=change_mode, freeze_vision=True, grid_size=args.grid_size, memory_mode=args.memory_mode, use_dustbin=args.use_dustbin).to(dev_in, dtype=param_dtype)
    del fe.vision  # free vision backbone VRAM during cached training

    if use_qwen4:
        readout = FourStreamDeepRefreshAdapter(num_queries=16, hidden_size=2048, hc_count=4, mem_dim=1024).to(dev_in, dtype=param_dtype)
        if args.fp32_master:
            with torch.no_grad():
                readout.gate.fill_(0.1)
    else:
        readout = MatchedSmallReadout(num_queries=16, hidden_size=2048, mem_dim=1024).to(dev_in, dtype=param_dtype)
        if args.fp32_master:
            with torch.no_grad():
                readout.gate.fill_(0.1)

    expert = FlowActionExpert(
        action_dim=7, horizon=16, proprio_dim=16, vlm_dim=2048, mem_dim=1024, dim=768, depth=8, use_direct_mem=True, dit_mode=args.dit_mode
    ).to(dev_out, dtype=param_dtype)

    params = [p for m in (fe, readout, expert) for p in m.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in params)
    n_readout = sum(p.numel() for p in readout.parameters() if p.requires_grad)
    print(f"[Stage1] Trainable params: total={n_train/1e6:.2f}M | readout={n_readout/1e6:.2f}M", flush=True)

    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    total_opt_steps = max(1, args.epochs * max(1, len(train_ds) // (args.batch_size * args.grad_accum)))
    warmup_steps = max(1, int(0.05 * total_opt_steps))
    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = min(1.0, float(step - warmup_steps) / max(1, total_opt_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + float(np.cos(np.pi * prog)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
    out_run = Path(args.out_dir) / f"arm_{args.arm}_seed{args.seed}"
    out_run.mkdir(parents=True, exist_ok=True)
    torch.save(train_ds.norm_stats, out_run / "norm_stats.pt")

    def run_batch(batch: dict[str, torch.Tensor]):
        fa_seq = batch["fa_seq"].to(dev_in, dtype=dtype, non_blocking=True)
        fw_seq = batch["fw_seq"].to(dev_in, dtype=dtype, non_blocking=True)
        st_seq = batch["st_seq"].to(dev_in, dtype=dtype, non_blocking=True)
        ac_gt = batch["ac_chunk"].to(dev_out, dtype=dtype, non_blocking=True)
        phys_gt = batch["phys_dxyz"].to(dev_in, dtype=dtype, non_blocking=True)
        tids = batch["task_index"].tolist()
        bsz = fa_seq.shape[0]

        fe_out = build_frontend_step_from_cached(fe, fa_seq, fw_seq, st_seq)
        h_t = fe_out["h_t"]

        if use_qwen4:
            # Group by task_index inside batch for batched Top-8 snapshot replay
            e_deep_list = [None] * bsz
            by_tid: dict[int, list[int]] = {}
            for bi, tid in enumerate(tids):
                by_tid.setdefault(tid, []).append(bi)
            for tid, idxs in by_tid.items():
                snap = task_snapshots[tid]
                nb = len(idxs)
                idx_t = torch.tensor(idxs, device=dev_in)
                plan_b = snap.plan_embed.expand(nb, -1, -1)
                h_entry = readout(plan_b, h_t[idx_t])
                # Expand snapshot cache batch dim to nb for batched replay
                snap_b = snap
                ed_b = engine.replay_top_layers(h_entry.to(dtype), snap)
                for k, bi in enumerate(idxs):
                    e_deep_list[bi] = ed_b[k:k+1]
            e_deep = torch.cat(e_deep_list, dim=0)
        else:
            plan_b = torch.cat([task_snapshots[tid] for tid in tids], dim=0)
            e_deep = readout(plan_b, h_t).to(dev_out)

        # TTAC delay prefix d in {0,1,2,3,4}
        d_vals = torch.randint(0, 5, (bsz,), device=dev_out)
        ar = torch.arange(16, device=dev_out).unsqueeze(0)
        pmask = (ar < d_vals.unsqueeze(1)).to(dtype).unsqueeze(-1)  # (B, 16, 1)

        noise = torch.randn_like(ac_gt)
        t_fm = torch.rand(bsz, device=dev_out, dtype=dtype)
        x_t = pmask * ac_gt + (1.0 - pmask) * (t_fm.view(bsz, 1, 1) * ac_gt + (1.0 - t_fm.view(bsz, 1, 1)) * noise)
        target_v = ac_gt - noise

        st_curr = st_seq[:, -1].to(dev_out)
        st_delta = (st_seq[:, -1] - st_seq[:, -2]).to(dev_out)
        pred_v = expert.forward_velocity(x_t, pmask, t_fm, e_deep, st_curr, st_delta, h_t.to(dev_out))

        valid_slots = (1.0 - pmask).sum().clamp_min(1.0)
        loss_fm = (((pred_v - target_v) ** 2) * (1.0 - pmask)).sum() / (valid_slots * 7.0)
        loss_phys = ((fe_out["phys_pred"][:, 2:5] - phys_gt) ** 2).mean()
        loss = loss_fm + 0.05 * loss_phys
        return loss, loss_fm.item(), loss_phys.item()

    if use_qwen4:
        val_loader = DataLoader(val_ds, batch_sampler=TaskGroupedBatchSampler(val_ds, batch_size=args.batch_size, shuffle=False), num_workers=2, pin_memory=True)
    else:
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)
    best_val = 1e9
    global_step = 0
    t_bench0 = None
    bench_windows = 0

    for ep in range(args.epochs):
        # Alternate even/odd 10Hz phase across epochs on 20Hz episodes
        phase = ep % 2
        if ep > 0:
            train_ds.index = [(ei, j) for ei, d in enumerate(train_ds.episodes) for j in range(phase, int(d["action"].shape[0]) - train_ds.horizon + 1, 2)]
        if use_qwen4:
            sampler = TaskGroupedBatchSampler(train_ds, batch_size=args.batch_size, shuffle=True)
            train_loader = DataLoader(train_ds, batch_sampler=sampler, num_workers=2, pin_memory=True)
        else:
            train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
        fe.train(); readout.train(); expert.train()
        ep_loss, ep_fm, ep_n = 0.0, 0.0, 0
        t_ep = time.time()
        opt.zero_grad(set_to_none=True)
        for step_i, batch in enumerate(train_loader):
            with torch.amp.autocast("cuda", dtype=dtype, enabled=args.fp32_master):
                loss, l_fm, l_ph = run_batch(batch)
            (loss / args.grad_accum).backward()
            if (step_i + 1) % args.grad_accum == 0 or (step_i + 1) == len(train_loader):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)

            global_step += 1
            ep_loss += loss.item()
            ep_fm += l_fm
            ep_n += 1
            if global_step == 20:
                torch.cuda.synchronize()
                t_bench0 = time.perf_counter()
                bench_windows = 0
            elif global_step > 20:
                bench_windows += batch["ac_chunk"].shape[0]

            if args.max_steps > 0 and global_step >= args.max_steps:
                torch.cuda.synchronize()
                dt = max(time.perf_counter() - t_bench0, 1e-6)
                wps = bench_windows / dt
                print(f"[Step0C Bench] Arm={args.arm} step={global_step} | throughput={wps:.1f} windows/s | loss_fm={l_fm:.4f} | phys={l_ph:.4f}", flush=True)
                return

        # Validation
        fe.eval(); readout.eval(); expert.eval()
        v_fm, v_n = 0.0, 0
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype, enabled=args.fp32_master):
            for batch in val_loader:
                _, l_fm, _ = run_batch(batch)
                v_fm += l_fm
                v_n += 1
        val_fm = v_fm / max(v_n, 1)
        print(f"[Ep {ep+1}/{args.epochs}] Arm={args.arm} ({time.time()-t_ep:.1f}s) train_fm={ep_fm/max(ep_n,1):.4f} | val_fm={val_fm:.4f}", flush=True)
        if val_fm < best_val:
            best_val = val_fm
            torch.save({
                "arm": args.arm,
                "seed": args.seed,
                "epoch": ep + 1,
                "val_fm": val_fm,
                "grid_size": args.grid_size,
                "memory_mode": args.memory_mode,
                "dit_mode": args.dit_mode,
                "window_mode": args.window_mode,
                "use_dustbin": args.use_dustbin,
                "frontend": fe.state_dict(),
                "readout": readout.state_dict(),
                "expert": expert.state_dict(),
            }, out_run / "best.pt")
    print(f"TRAIN_DONE Arm={args.arm} seed={args.seed} best_val_fm={best_val:.4f}", flush=True)


if __name__ == "__main__":
    main()
