"""Representation & causal intervention probe (effective rank PR + modality/pathway sensitivity)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/lfs1/users/hzpi/stream_reflect_vla")
from models.temporal_frontend import DualCueTemporalFrontend
from models.flow_expert import FlowActionExpert
from train.train_stage1_fast_path import MatchedSmallReadout, build_frontend_step_from_cached


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--cache-dir", required=True)
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    dtype = torch.bfloat16
    ck = torch.load(Path(args.ckpt_dir) / "best.pt", map_location="cpu", weights_only=True)
    ns = torch.load(Path(args.ckpt_dir) / "norm_stats.pt", map_location="cpu", weights_only=True)
    grid_size = int(ck.get("grid_size", 8))
    mem_mode = str(ck.get("memory_mode", "free_perceiver"))

    fe = DualCueTemporalFrontend(change_mode="correspondence", freeze_vision=True, grid_size=grid_size, memory_mode=mem_mode).to(dev, dtype=dtype)
    fe.load_state_dict(ck["frontend"], strict=False); fe.eval()
    del fe.vision
    readout = MatchedSmallReadout(num_queries=16, hidden_size=2048, mem_dim=1024).to(dev, dtype=dtype)
    readout.load_state_dict(ck["readout"]); readout.eval()
    expert = FlowActionExpert(action_dim=7, horizon=16, proprio_dim=16, vlm_dim=2048, mem_dim=1024, dim=768, depth=8, use_direct_mem=True).to(dev, dtype=dtype)
    expert.load_state_dict(ck["expert"]); expert.eval()

    g_task = torch.Generator().manual_seed(12345)
    snaps = {i: torch.randn(1, 16, 2048, generator=g_task).to(dev, dtype=dtype) * 0.05 for i in range(10)}

    manifest = json.load(open(f"{args.cache_dir}/manifest.json"))
    val_items = manifest["splits"]["val"]
    st_mean, st_std = ns["state_mean"], ns["state_std"]

    # Build 2 windows per val episode (at 1/3 and 2/3) -> 86 paired windows
    wins_a, wins_b = [], []
    for it in val_items:
        d = torch.load(it["path"], map_location="cpu", weights_only=True)
        T = int(d["action"].shape[0])
        tid = int(d["task_index"])
        for frac, bucket in [(1 / 3, wins_a), (2 / 3, wins_b)]:
            j = max(6, min(T - 17, int(T * frac)))
            fidx = [max(0, j - 6), max(0, j - 4), max(0, j - 2), j]
            st = (d["eef_state16"][fidx] - st_mean) / st_std
            bucket.append((d["fa"][fidx], d["fw"][fidx], st, tid))

    prs, rel_rms_list = [], []
    diffs = {k: [] for k in ["orig_rms", "slot_mean", "swap_readout_only", "swap_dit_mem_only", "swap_eef", "swap_wrist", "swap_agent", "shuffle_task"]}

    def sample_det(e_deep, st_curr, st_delta, h_mem, seed):
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        return expert.sample_chunk(e_deep, st_curr, st_delta, h_mem=h_mem, num_steps=8)[:, :2, :].float()

    for idx in range(len(wins_a)):
        fa1, fw1, st1, tid1 = wins_a[idx]
        fa2, fw2, st2, tid2 = wins_b[idx]
        fa1, fw1, st1 = fa1.unsqueeze(0).to(dev, dtype), fw1.unsqueeze(0).to(dev, dtype), st1.unsqueeze(0).to(dev, dtype)
        fa2, fw2, st2 = fa2.unsqueeze(0).to(dev, dtype), fw2.unsqueeze(0).to(dev, dtype), st2.unsqueeze(0).to(dev, dtype)

        h1 = build_frontend_step_from_cached(fe, fa1, fw1, st1)["h_t"]
        h2 = build_frontend_step_from_cached(fe, fa2, fw2, st2)["h_t"]

        # Effective rank (participation ratio) of centered 32 slots
        hf = h1[0].float()
        hc = hf - hf.mean(dim=0, keepdim=True)
        rel_rms_list.append((hc.norm() / (hf.norm() + 1e-8)).item())
        svals = torch.linalg.svdvals(hc)
        p = svals ** 2
        pr = ((p.sum() ** 2) / (p.pow(2).sum() + 1e-12)).item()
        prs.append(pr)

        st_c, st_d = st1[:, -1], st1[:, -1] - st1[:, -2]
        ed1 = readout(snaps[tid1], h1)
        a_orig = sample_det(ed1, st_c, st_d, h1, 5000 + idx)
        diffs["orig_rms"].append(a_orig.pow(2).mean().sqrt().item())

        # 1. Replace 32 slots with their mean
        h_mean = h1.mean(dim=1, keepdim=True).expand_as(h1)
        a_mean = sample_det(readout(snaps[tid1], h_mean), st_c, st_d, h_mean, 5000 + idx)
        diffs["slot_mean"].append((a_mean - a_orig).pow(2).mean().sqrt().item())

        # 2. Swap Readout input only
        a_ro = sample_det(readout(snaps[tid1], h2), st_c, st_d, h1, 5000 + idx)
        diffs["swap_readout_only"].append((a_ro - a_orig).pow(2).mean().sqrt().item())

        # 3. Swap DiT direct h_mem only
        a_dm = sample_det(ed1, st_c, st_d, h2, 5000 + idx)
        diffs["swap_dit_mem_only"].append((a_dm - a_orig).pow(2).mean().sqrt().item())

        # 4. Swap EEF / wrist / agent inside frontend
        for name, (fa_i, fw_i, st_i) in [
            ("swap_eef", (fa1, fw1, st2)),
            ("swap_wrist", (fa1, fw2, st1)),
            ("swap_agent", (fa2, fw1, st1)),
        ]:
            hi = build_frontend_step_from_cached(fe, fa_i, fw_i, st_i)["h_t"]
            ai = sample_det(readout(snaps[tid1], hi), st_c, st_d, hi, 5000 + idx)
            diffs[name].append((ai - a_orig).pow(2).mean().sqrt().item())

        # 5. Shuffle task
        tid_alt = (tid1 + 1) % 10
        a_tk = sample_det(readout(snaps[tid_alt], h1), st_c, st_d, h1, 5000 + idx)
        diffs["shuffle_task"].append((a_tk - a_orig).pow(2).mean().sqrt().item())

    print(f"=== PROBE {Path(args.ckpt_dir).name} (grid={grid_size}, mode={mem_mode}, ep={ck.get('epoch')}, val_fm={ck.get('val_fm'):.4f}) ===")
    print(f"  readout.gate = {readout.gate.item():.5f}")
    print(f"  H_t centered rel_rms = {np.median(rel_rms_list):.4f} | PR median = {np.median(prs):.2f} (P90 = {np.percentile(prs, 90):.2f})")
    for k, v in diffs.items():
        print(f"  {k:20s}: {np.mean(v):.5f}")


if __name__ == "__main__":
    main()
