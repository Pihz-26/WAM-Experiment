"""Train C* (8-layer DiT, E1+Dustbin) + Qwen4 L39 + 15-paraphrase augmentation + SupCon semantic regularization."""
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


def supcon_loss(emb: torch.Tensor, labels: torch.Tensor, temp: float = 0.1) -> torch.Tensor:
    """Supervised contrastive loss pulling same-task paraphrases together and pushing different tasks apart."""
    z = F.normalize(emb.float(), dim=-1)
    sim = (z @ z.T) / temp
    bsz = z.shape[0]
    eye = torch.eye(bsz, device=z.device, dtype=torch.bool)
    sim = sim.masked_fill(eye, -1e4)
    pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)) & (~eye)
    has_pos = pos_mask.any(dim=1)
    if not has_pos.any():
        return torch.tensor(0.0, device=z.device)
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    mean_log_pos = (log_prob * pos_mask.float()).sum(dim=1) / pos_mask.float().sum(dim=1).clamp_min(1.0)
    return -mean_log_pos[has_pos].mean()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--supcon-w", type=float, default=0.15)
    ap.add_argument("--cache-dir", default="/lfs2/users/hzpi/datasets/dinov3_cache/libero_goal")
    ap.add_argument("--para-pt", default="/lfs2/users/hzpi/datasets/dinov3_cache/libero_goal_qwen4_l39_para.pt")
    ap.add_argument("--out-dir", default="/lfs1/users/hzpi/stream_reflect_vla/checkpoints_l39_para")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device("cuda:0")
    dtype = torch.bfloat16

    pdata = torch.load(args.para_pt, map_location="cpu", weights_only=False)
    # Build padded tensor (10, 15, 32, 2048) + pad_mask (10, 15, 32)
    max_len = 32
    sem_all = torch.zeros((10, 15, max_len, 2048), dtype=torch.bfloat16)
    mask_all = torch.ones((10, 15, max_len), dtype=torch.bool)
    for tid in range(10):
        for pi, (_, feat) in enumerate(pdata["train_feats"][tid]):
            L = min(feat.shape[0], max_len)
            sem_all[tid, pi, :L, :] = feat[-L:].to(torch.bfloat16)
            mask_all[tid, pi, :L] = False
    sem_all = sem_all.to(dev)
    mask_all = mask_all.to(dev)

    t0 = time.time()
    train_ds = CachedLiberoDataset(args.cache_dir, "train", horizon=16, stride=2, phase=0, window_mode="multiscale_800ms")
    val_ds = CachedLiberoDataset(args.cache_dir, "val", horizon=16, stride=2, phase=0, norm_stats=train_ds.norm_stats, window_mode="multiscale_800ms")
    print(f"[C*+L39+Para] Dataset loaded in {time.time()-t0:.1f}s | train={len(train_ds)} val={len(val_ds)}", flush=True)

    fe = DualCueTemporalFrontend(
        change_mode="correspondence", freeze_vision=True, grid_size=8, memory_mode="spatial_anchored", use_dustbin=True
    ).to(dev, dtype=torch.float32)
    del fe.vision

    expert = LayerAlignedFlowExpert(
        action_dim=7, horizon=16, proprio_dim=16, vlm_dim=2048, mem_dim=1024, dim=768, depth=8
    ).to(dev, dtype=torch.float32)

    params = [p for m in (fe, expert) for p in m.parameters() if p.requires_grad]
    print(f"[C*+L39+Para] Trainable params: {sum(p.numel() for p in params)/1e6:.2f}M", flush=True)

    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    total_steps = max(1, args.epochs * max(1, len(train_ds) // args.batch_size))
    warmup_steps = max(1, int(0.05 * total_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = min(1.0, float(step - warmup_steps) / max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + float(np.cos(np.pi * prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
    out_run = Path(args.out_dir) / f"cstar_l39_para_seed{args.seed}"
    out_run.mkdir(parents=True, exist_ok=True)
    torch.save(train_ds.norm_stats, out_run / "norm_stats.pt")

    def run_batch(batch, is_train: bool = True):
        fa_seq = batch["fa_seq"].to(dev, dtype=dtype, non_blocking=True)
        fw_seq = batch["fw_seq"].to(dev, dtype=dtype, non_blocking=True)
        st_seq = batch["st_seq"].to(dev, dtype=dtype, non_blocking=True)
        ac_gt = batch["ac_chunk"].to(dev, dtype=dtype, non_blocking=True)
        phys_gt = batch["phys_dxyz"].to(dev, dtype=dtype, non_blocking=True)
        tids = batch["task_index"].to(dev, non_blocking=True)
        bsz = fa_seq.shape[0]

        if is_train:
            pidx = torch.randint(0, 15, (bsz,), device=dev)
        else:
            pidx = torch.zeros((bsz,), device=dev, dtype=torch.long)  # canonical original phrasing for val
        sem_1 = sem_all[tids, pidx]      # (B, 32, 2048)
        mask_b = mask_all[tids, pidx]    # (B, 32)
        if is_train:
            sem_1 = sem_1 + torch.randn_like(sem_1) * 0.05
            sem_1 = F.dropout(sem_1, p=0.1, training=True)

        # Supervised contrastive semantic alignment on masked mean-pooled sem_proj(L39)
        sem_proj_out = expert.sem_proj(sem_1)  # (B, 32, 768)
        valid_f = (~mask_b).unsqueeze(-1).to(sem_proj_out.dtype)
        sem_pooled = (sem_proj_out * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp_min(1.0)
        loss_sc = supcon_loss(sem_pooled, tids, temp=0.1) if is_train else torch.tensor(0.0, device=dev)

        sem_8l = sem_1.unsqueeze(1).expand(-1, 8, -1, -1)
        fe_out = build_frontend_step_from_cached(fe, fa_seq, fw_seq, st_seq)
        h_t = fe_out["h_t"]

        d_vals = torch.randint(0, 5, (bsz,), device=dev)
        ar = torch.arange(16, device=dev).unsqueeze(0)
        pmask = (ar < d_vals.unsqueeze(1)).to(dtype).unsqueeze(-1)
        noise = torch.randn_like(ac_gt)
        t_fm = torch.rand(bsz, device=dev, dtype=dtype)
        x_t = pmask * ac_gt + (1.0 - pmask) * (t_fm.view(bsz, 1, 1) * ac_gt + (1.0 - t_fm.view(bsz, 1, 1)) * noise)
        target_v = ac_gt - noise

        st_curr = st_seq[:, -1]
        st_delta = st_seq[:, -1] - st_seq[:, -2]
        pred_v = expert.forward_velocity(x_t, pmask, t_fm, sem_8l, mask_b, st_curr, st_delta, h_t)

        valid_slots = (1.0 - pmask).sum().clamp_min(1.0)
        loss_fm = (((pred_v - target_v) ** 2) * (1.0 - pmask)).sum() / (valid_slots * 7.0)
        loss_phys = ((fe_out["phys_pred"][:, 2:5] - phys_gt) ** 2).mean()
        return loss_fm + 0.05 * loss_phys + args.supcon_w * loss_sc, loss_fm.item(), loss_sc.item()

    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)
    best_val = 1e9
    for ep in range(args.epochs):
        phase = ep % 2
        if ep > 0:
            train_ds.index = [(ei, j) for ei, d in enumerate(train_ds.episodes) for j in range(phase, int(d["action"].shape[0]) - train_ds.horizon + 1, 2)]
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
        fe.train(); expert.train()
        ep_fm, ep_sc, ep_n = 0.0, 0.0, 0
        t_ep = time.time()
        for batch in train_loader:
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=dtype):
                loss, l_fm, l_sc = run_batch(batch, is_train=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            ep_fm += l_fm; ep_sc += l_sc; ep_n += 1

        fe.eval(); expert.eval()
        v_fm, v_n = 0.0, 0
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype):
            for batch in val_loader:
                _, l_fm, _ = run_batch(batch, is_train=False)
                v_fm += l_fm; v_n += 1
        val_fm = v_fm / max(v_n, 1)
        print(f"[Ep {ep+1}/{args.epochs}] C*+L39+Para ({time.time()-t_ep:.1f}s) train_fm={ep_fm/max(ep_n,1):.4f} supcon={ep_sc/max(ep_n,1):.4f} | val_fm={val_fm:.4f}", flush=True)
        if val_fm < best_val:
            best_val = val_fm
            torch.save({
                "seed": args.seed, "epoch": ep + 1, "val_fm": val_fm,
                "frontend": fe.state_dict(), "expert": expert.state_dict(),
            }, out_run / "best.pt")
    print(f"TRAIN_DONE C*+L39+Para seed={args.seed} best_val_fm={best_val:.4f}", flush=True)


if __name__ == "__main__":
    main()
