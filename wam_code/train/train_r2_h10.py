"""Train Route 2-H10 (10-layer Qwen4 QSA hidden states) vs parameter-matched C10 (fixed random features)."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, "/lfs1/users/hzpi/stream_reflect_vla")
from models.temporal_frontend import DualCueTemporalFrontend
from models.flow_expert_r2 import LayerAlignedFlowExpert
from train.train_stage1_fast_path import CachedLiberoDataset, build_frontend_step_from_cached


def pad_qsa10_dict(raw_feats: dict[int, torch.Tensor], max_len: int = 32, random_match: bool = False):
    """Pad each (10, L, 2048) -> (10, max_len, 2048) + pad_mask (max_len,) True=pad."""
    g = torch.Generator().manual_seed(98765)
    padded, masks = {}, {}
    for tid, feat in sorted(raw_feats.items()):
        L = min(feat.shape[1], max_len)
        buf = torch.zeros((10, max_len, 2048), dtype=torch.bfloat16)
        mask = torch.ones((max_len,), dtype=torch.bool)
        if random_match:
            rf = torch.randn((10, L, 2048), generator=g)
            rf = F.layer_norm(rf, (2048,)).to(torch.bfloat16)
            buf[:, :L, :] = rf
        else:
            buf[:, :L, :] = feat[:, -L:, :].to(torch.bfloat16)
        mask[:L] = False
        padded[tid] = buf
        masks[tid] = mask
    return padded, masks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["r2_h10", "c10_rand"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--cache-dir", default="/lfs2/users/hzpi/datasets/dinov3_cache/libero_goal")
    ap.add_argument("--qsa10-pt", default="/lfs2/users/hzpi/datasets/dinov3_cache/libero_goal_qwen4_qsa10.pt")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device("cuda:0")
    dtype = torch.bfloat16

    qsa_data = torch.load(args.qsa10_pt, map_location="cpu", weights_only=False)
    sem_dict, mask_dict = pad_qsa10_dict(qsa_data["task_feats"], max_len=32, random_match=(args.mode == "c10_rand"))
    sem_table = torch.stack([sem_dict[i] for i in range(10)], dim=0).to(dev)    # (10, 10, 32, 2048)
    mask_table = torch.stack([mask_dict[i] for i in range(10)], dim=0).to(dev)  # (10, 32)

    t0 = time.time()
    train_ds = CachedLiberoDataset(args.cache_dir, "train", horizon=16, stride=2, phase=0, window_mode="multiscale_800ms")
    val_ds = CachedLiberoDataset(args.cache_dir, "val", horizon=16, stride=2, phase=0, norm_stats=train_ds.norm_stats, window_mode="multiscale_800ms")
    print(f"[{args.mode}] Dataset loaded in {time.time()-t0:.1f}s | train={len(train_ds)} val={len(val_ds)}", flush=True)

    fe = DualCueTemporalFrontend(
        change_mode="correspondence", freeze_vision=True, grid_size=8, memory_mode="spatial_anchored", use_dustbin=True
    ).to(dev, dtype=torch.float32)
    del fe.vision

    expert = LayerAlignedFlowExpert(
        action_dim=7, horizon=16, proprio_dim=16, vlm_dim=2048, mem_dim=1024, dim=768, depth=10
    ).to(dev, dtype=torch.float32)

    params = [p for m in (fe, expert) for p in m.parameters() if p.requires_grad]
    print(f"[{args.mode}] Trainable params: total={sum(p.numel() for p in params)/1e6:.2f}M", flush=True)

    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    total_steps = max(1, args.epochs * max(1, len(train_ds) // args.batch_size))
    warmup_steps = max(1, int(0.05 * total_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = min(1.0, float(step - warmup_steps) / max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + float(np.cos(np.pi * prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
    out_run = Path(args.out_dir) / f"{args.mode}_seed{args.seed}"
    out_run.mkdir(parents=True, exist_ok=True)
    torch.save(train_ds.norm_stats, out_run / "norm_stats.pt")

    def run_batch(batch):
        fa_seq = batch["fa_seq"].to(dev, dtype=dtype, non_blocking=True)
        fw_seq = batch["fw_seq"].to(dev, dtype=dtype, non_blocking=True)
        st_seq = batch["st_seq"].to(dev, dtype=dtype, non_blocking=True)
        ac_gt = batch["ac_chunk"].to(dev, dtype=dtype, non_blocking=True)
        phys_gt = batch["phys_dxyz"].to(dev, dtype=dtype, non_blocking=True)
        tids = batch["task_index"].to(dev, non_blocking=True)
        bsz = fa_seq.shape[0]

        fe_out = build_frontend_step_from_cached(fe, fa_seq, fw_seq, st_seq)
        h_t = fe_out["h_t"]
        sem_b = sem_table[tids]
        mask_b = mask_table[tids]

        d_vals = torch.randint(0, 5, (bsz,), device=dev)
        ar = torch.arange(16, device=dev).unsqueeze(0)
        pmask = (ar < d_vals.unsqueeze(1)).to(dtype).unsqueeze(-1)
        noise = torch.randn_like(ac_gt)
        t_fm = torch.rand(bsz, device=dev, dtype=dtype)
        x_t = pmask * ac_gt + (1.0 - pmask) * (t_fm.view(bsz, 1, 1) * ac_gt + (1.0 - t_fm.view(bsz, 1, 1)) * noise)
        target_v = ac_gt - noise

        st_curr = st_seq[:, -1]
        st_delta = st_seq[:, -1] - st_seq[:, -2]
        pred_v = expert.forward_velocity(x_t, pmask, t_fm, sem_b, mask_b, st_curr, st_delta, h_t)

        valid_slots = (1.0 - pmask).sum().clamp_min(1.0)
        loss_fm = (((pred_v - target_v) ** 2) * (1.0 - pmask)).sum() / (valid_slots * 7.0)
        loss_phys = ((fe_out["phys_pred"][:, 2:5] - phys_gt) ** 2).mean()
        return loss_fm + 0.05 * loss_phys, loss_fm.item()

    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)
    best_val = 1e9
    for ep in range(args.epochs):
        phase = ep % 2
        if ep > 0:
            train_ds.index = [(ei, j) for ei, d in enumerate(train_ds.episodes) for j in range(phase, int(d["action"].shape[0]) - train_ds.horizon + 1, 2)]
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
        fe.train(); expert.train()
        ep_fm, ep_n = 0.0, 0
        t_ep = time.time()
        for batch in train_loader:
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=dtype):
                loss, l_fm = run_batch(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            ep_fm += l_fm; ep_n += 1

        fe.eval(); expert.eval()
        v_fm, v_n = 0.0, 0
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype):
            for batch in val_loader:
                _, l_fm = run_batch(batch)
                v_fm += l_fm; v_n += 1
        val_fm = v_fm / max(v_n, 1)
        print(f"[Ep {ep+1}/{args.epochs}] {args.mode} ({time.time()-t_ep:.1f}s) train_fm={ep_fm/max(ep_n,1):.4f} | val_fm={val_fm:.4f}", flush=True)
        if val_fm < best_val:
            best_val = val_fm
            torch.save({
                "mode": args.mode, "seed": args.seed, "epoch": ep + 1, "val_fm": val_fm,
                "frontend": fe.state_dict(), "expert": expert.state_dict(),
            }, out_run / "best.pt")
    print(f"TRAIN_DONE mode={args.mode} seed={args.seed} best_val_fm={best_val:.4f}", flush=True)


if __name__ == "__main__":
    main()
