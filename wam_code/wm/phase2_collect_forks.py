"""Phase 2: Collect task-agnostic, self-supervised same-state 4-way forked physics transitions in MuJoCo."""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/lfs1/users/hzpi/stream_reflect_vla")
from models.temporal_frontend import DualCueTemporalFrontend
from models.flow_expert import FlowActionExpert
from train.train_stage1_fast_path import MatchedSmallReadout, build_frontend_step_from_cached
from eval.eval_stage1_pilot import obs_to_eef16, find_free_target_body
from wm.mujoco_fork import snapshot_env, restore_env
from libero.libero.envs import OffScreenRenderEnv


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-ids", required=True, help="Comma-separated task indices, e.g. 0,1")
    ap.add_argument("--n-init", type=int, default=15, help="Init states per task (0..11 train, 12..14 val)")
    ap.add_argument("--horizon", type=int, default=8, help="8 ticks @ 20Hz = 0.4s physical consequence horizon")
    ap.add_argument("--ckpt-dir", default="/lfs1/users/hzpi/stream_reflect_vla/checkpoints_dustbin/E1_dustbin_800ms/arm_C_seed0")
    ap.add_argument("--out-dir", default="/lfs2/users/hzpi/datasets/wm_forks_goal")
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    dtype = torch.bfloat16
    ck = torch.load(Path(args.ckpt_dir) / "best.pt", map_location="cpu", weights_only=True)
    ns = torch.load(Path(args.ckpt_dir) / "norm_stats.pt", map_location="cpu", weights_only=True)

    fe = DualCueTemporalFrontend(
        change_mode="correspondence", freeze_vision=True, grid_size=8, memory_mode="spatial_anchored", use_dustbin=True
    ).to(dev, dtype=dtype)
    fe.load_state_dict(ck["frontend"], strict=False); fe.eval()

    readout = MatchedSmallReadout(num_queries=16, hidden_size=2048, mem_dim=1024).to(dev, dtype=dtype)
    readout.load_state_dict(ck["readout"]); readout.eval()

    expert = FlowActionExpert(
        action_dim=7, horizon=16, proprio_dim=16, vlm_dim=2048, mem_dim=1024, dim=768, depth=8, use_direct_mem=True, dit_mode="concat"
    ).to(dev, dtype=dtype)
    expert.load_state_dict(ck["expert"]); expert.eval()

    g_task = torch.Generator().manual_seed(12345)
    task_snaps = {i: torch.randn(1, 16, 2048, generator=g_task).to(dev, dtype=dtype) * 0.05 for i in range(10)}
    mean_img = torch.tensor([0.485, 0.456, 0.406], device=dev, dtype=dtype).view(1, 3, 1, 1)
    std_img = torch.tensor([0.229, 0.224, 0.225], device=dev, dtype=dtype).view(1, 3, 1, 1)
    st_mean, st_std = ns["state_mean"].numpy(), ns["state_std"].numpy()
    ac_mean, ac_std = ns["action_mean"].to(dev, dtype=dtype), ns["action_std"].to(dev, dtype=dtype)

    @torch.no_grad()
    def encode_obs_imgs(obs: dict):
        ag = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        wr = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
        ta = (torch.from_numpy(ag).to(dev).permute(2, 0, 1).unsqueeze(0).to(dtype).div_(255.0) - mean_img) / std_img
        tw = (torch.from_numpy(wr).to(dev).permute(2, 0, 1).unsqueeze(0).to(dtype).div_(255.0) - mean_img) / std_img
        return fe.encode_dual_cameras(ta, tw)

    @torch.no_grad()
    def propose_chunk(hist_fa, hist_fw, hist_st, tid: int):
        h_fa_l, h_fw_l, h_st_l = list(hist_fa), list(hist_fw), list(hist_st)
        pick = [0, 4, 7, 8]
        fa_seq = torch.stack([h_fa_l[i] for i in pick], dim=1)
        fw_seq = torch.stack([h_fw_l[i] for i in pick], dim=1)
        st_seq = torch.stack([h_st_l[i] for i in pick], dim=1)
        h_t = build_frontend_step_from_cached(fe, fa_seq, fw_seq, st_seq)["h_t"]
        e_deep = readout(task_snaps[tid], h_t)
        st_curr, st_delta = st_seq[:, -1], st_seq[:, -1] - st_seq[:, -2]
        return (expert.sample_chunk(e_deep, st_curr, st_delta, h_mem=h_t, num_steps=8) * ac_std + ac_mean)[0].float().cpu().numpy()

    tasks_meta = [json.loads(l) for l in open("/lfs2/users/hzpi/datasets/libero/libero_goal_no_noops_lerobot/meta/tasks.jsonl")]
    tids = [int(x) for x in args.task_ids.split(",")]
    t0 = time.time()

    for tid in tids:
        lang = tasks_meta[tid]["task"].lower().strip()
        tname = lang.replace(" ", "_")
        bddl = f"/lfs1/users/hzpi/third_party/LIBERO-Plus/libero/libero/bddl_files/libero_goal/{tname}.bddl"
        init_f = f"/lfs1/users/hzpi/third_party/LIBERO-Plus/libero/libero/init_files/libero_goal/{tname}.pruned_init"
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
        init_states = torch.load(init_f, weights_only=False)
        n_run = min(args.n_init, len(init_states))

        # Store compact tensors per task: each fork group has 1 base state + 4 action outcomes
        fa_t_list, fw_t_list, eef_t_list = [], [], []
        act4_list, fa_n4_list, fw_n4_list, eef_n4_list = [], [], [], []
        obj_d4_list, split_list = [], []

        for init_i in range(n_run):
            rng = np.random.default_rng(70000 + tid * 100 + init_i)
            torch.manual_seed(70000 + tid * 100 + init_i)
            env.reset()
            obs = env.set_init_state(init_states[init_i])
            for _ in range(10):
                obs, _, _, _ = env.step([0.0] * 6 + [-1.0])

            target_bid = find_free_target_body(env)
            prev_ee6 = None
            hist_fa, hist_fw, hist_st = deque(maxlen=9), deque(maxlen=9), deque(maxlen=9)
            aq = deque()
            fork_ticks = sorted(rng.choice(np.arange(16, 150, 8), size=10, replace=False).tolist())
            fork_set = set(fork_ticks)
            split_id = 0 if init_i < 12 else 1  # 0=train, 1=val

            for step_cnt in range(160):
                if step_cnt % 2 == 0 or len(hist_fa) == 0:
                    fa_cur, fw_cur = encode_obs_imgs(obs)
                    eef16, prev_ee6 = obs_to_eef16(obs, prev_ee6)
                    st_n = torch.from_numpy((eef16 - st_mean) / st_std).to(dev, dtype=dtype).unsqueeze(0)
                    if len(hist_fa) == 0:
                        for _ in range(9): hist_fa.append(fa_cur); hist_fw.append(fw_cur); hist_st.append(st_n)
                    else:
                        hist_fa.append(fa_cur); hist_fw.append(fw_cur); hist_st.append(st_n)

                if step_cnt in fork_set:
                    # Capture exact state and run 4 distinct 8-step action chunks from the SAME state!
                    snap = snapshot_env(env)
                    fa0, fw0 = encode_obs_imgs(obs)
                    eef0, _ = obs_to_eef16(obs, prev_ee6)
                    obj0 = env.env.sim.data._data.xpos[target_bid].copy() if target_bid is not None else np.zeros(3)

                    nom = propose_chunk(hist_fa, hist_fw, hist_st, tid)[: args.horizon].copy()
                    # Build 4 diverse continuous candidate chunks:
                    # 0: nominal C* chunk
                    # 1: XY push/shift perturbation
                    # 2: Z lift/descend + toggled gripper (creates real grasp vs empty-grasp contrast!)
                    # 3: smooth random continuous 6-DoF exploration
                    c1 = nom.copy()
                    c1[:, :2] = np.clip(c1[:, :2] + rng.uniform(-0.7, 0.7, size=(1, 2)), -1.0, 1.0)
                    c1[:, 2] = np.clip(c1[:, 2] + rng.uniform(-0.25, 0.25), -1.0, 1.0)

                    c2 = nom.copy()
                    c2[:, 2] = np.clip(c2[:, 2] + rng.choice([-0.55, 0.55]), -1.0, 1.0)
                    c2[:, 6] = 1.0 - (nom[:, 6] >= 0.5).astype(np.float32)

                    c3 = np.zeros_like(nom)
                    c3[:, :6] = np.clip(rng.normal(0.0, 0.5, size=(1, 6)) + rng.normal(0.0, 0.1, size=(args.horizon, 6)), -1.0, 1.0)
                    c3[:, 6] = float(rng.choice([0.0, 1.0]))

                    cands = [nom, c1, c2, c3]
                    fa_ns, fw_ns, eef_ns, obj_ds = [], [], [], []
                    for ch in cands:
                        obs_f = restore_env(env, snap)
                        p_ee = None if prev_ee6 is None else prev_ee6.copy()
                        for h_i in range(args.horizon):
                            a = ch[h_i].copy()
                            a[6] = -1.0 if a[6] >= 0.5 else 1.0
                            _, p_ee = obs_to_eef16(obs_f, p_ee)
                            obs_f, _, _, _ = env.step(a.tolist())
                        fan, fwn = encode_obs_imgs(obs_f)
                        eefn, _ = obs_to_eef16(obs_f, p_ee)
                        objn = env.env.sim.data._data.xpos[target_bid].copy() if target_bid is not None else np.zeros(3)
                        fa_ns.append(fan[0].cpu())
                        fw_ns.append(fwn[0].cpu())
                        eef_ns.append(torch.from_numpy(eefn))
                        obj_ds.append(torch.from_numpy((objn - obj0).astype(np.float32)))

                    # Restore main episode cleanly
                    obs = restore_env(env, snap)
                    fa_t_list.append(fa0[0].cpu())
                    fw_t_list.append(fw0[0].cpu())
                    eef_t_list.append(torch.from_numpy(eef0))
                    act4_list.append(torch.from_numpy(np.stack(cands, axis=0).astype(np.float32)))
                    fa_n4_list.append(torch.stack(fa_ns, dim=0))
                    fw_n4_list.append(torch.stack(fw_ns, dim=0))
                    eef_n4_list.append(torch.stack(eef_ns, dim=0))
                    obj_d4_list.append(torch.stack(obj_ds, dim=0))
                    split_list.append(split_id)

                if len(aq) == 0:
                    ch_main = propose_chunk(hist_fa, hist_fw, hist_st, tid)
                    for m in range(4): aq.append(ch_main[m])
                act = aq.popleft().copy()
                act[6] = -1.0 if act[6] >= 0.5 else 1.0
                _, prev_ee6 = obs_to_eef16(obs, prev_ee6)
                obs, _, _, _ = env.step(act.tolist())
                if env.check_success():
                    break
        env.close()
        out_pt = Path(args.out_dir) / f"forks_task{tid:02d}.pt"
        torch.save({
            "tid": tid,
            "fa_t": torch.stack(fa_t_list, dim=0),         # (N, 64, 768) bf16
            "fw_t": torch.stack(fw_t_list, dim=0),         # (N, 64, 768) bf16
            "eef_t": torch.stack(eef_t_list, dim=0),       # (N, 16) fp32
            "act4": torch.stack(act4_list, dim=0),         # (N, 4, 8, 7) fp32
            "fa_n4": torch.stack(fa_n4_list, dim=0),       # (N, 4, 64, 768) bf16
            "fw_n4": torch.stack(fw_n4_list, dim=0),       # (N, 4, 64, 768) bf16
            "eef_n4": torch.stack(eef_n4_list, dim=0),     # (N, 4, 16) fp32
            "audit_obj_d4": torch.stack(obj_d4_list, dim=0), # (N, 4, 3) fp32 — AUDIT ONLY!
            "split": torch.tensor(split_list, dtype=torch.long),
        }, out_pt)
        print(f"[Phase2] tid={tid:02d}: saved {len(fa_t_list)} fork groups ({len(fa_t_list)*4} transitions) in {time.time()-t0:.1f}s -> {out_pt}", flush=True)


if __name__ == "__main__":
    main()
