"""Phase 1: Exact MuJoCo-forked Coverage@K upper-bound probe under strong perturbations."""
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


def apply_strong_perturb(env, target_bid: int | None, perturb: str, step_cnt: int, p_tick: int, p_dir: np.ndarray):
    if perturb == "clean" or target_bid is None:
        return
    data = env.env.sim.data._data
    mass = float(env.env.sim.model._model.body_mass[target_bid])
    if perturb == "strong_push":
        if p_tick <= step_cnt < p_tick + 5:
            data.xfrc_applied[target_bid, :2] = p_dir * (12.0 * max(mass, 0.05))
        elif step_cnt == p_tick + 5:
            data.xfrc_applied[target_bid, :3] = 0.0
    elif perturb == "post_grasp_slip":
        if p_tick <= step_cnt < p_tick + 5:
            data.xfrc_applied[target_bid, :2] = p_dir * (14.0 * max(mass, 0.05))
            data.xfrc_applied[target_bid, 2] = -6.0 * max(mass, 0.05)
        elif step_cnt == p_tick + 5:
            data.xfrc_applied[target_bid, :3] = 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--perturb", choices=["strong_push", "post_grasp_slip"], required=True)
    ap.add_argument("--task-start", type=int, default=0)
    ap.add_argument("--task-end", type=int, default=10)
    ap.add_argument("--n-init", type=int, default=5)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--exec-steps", type=int, default=4)
    ap.add_argument("--ckpt-dir", default="/lfs1/users/hzpi/stream_reflect_vla/checkpoints_dustbin/E1_dustbin_800ms/arm_C_seed0")
    ap.add_argument("--out-json", required=True)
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
    def sample_chunk(hist_fa, hist_fw, hist_st, tid: int, sample_seed: int):
        torch.manual_seed(sample_seed)
        torch.cuda.manual_seed_all(sample_seed)
        h_fa_l, h_fw_l, h_st_l = list(hist_fa), list(hist_fw), list(hist_st)
        pick = [0, 4, 7, 8]
        fa_seq = torch.stack([h_fa_l[i] for i in pick], dim=1)
        fw_seq = torch.stack([h_fw_l[i] for i in pick], dim=1)
        st_seq = torch.stack([h_st_l[i] for i in pick], dim=1)
        h_t = build_frontend_step_from_cached(fe, fa_seq, fw_seq, st_seq)["h_t"]
        e_deep = readout(task_snaps[tid], h_t)
        st_curr, st_delta = st_seq[:, -1], st_seq[:, -1] - st_seq[:, -2]
        ch = (expert.sample_chunk(e_deep, st_curr, st_delta, h_mem=h_t, num_steps=8) * ac_std + ac_mean)[0].float().cpu().numpy()
        return ch

    tasks_meta = [json.loads(l) for l in open("/lfs2/users/hzpi/datasets/libero/libero_goal_no_noops_lerobot/meta/tasks.jsonl")]
    # Structured continuous geometric recovery offsets applied to first 8 ticks of candidate k=4..7
    geo_offsets = [
        np.array([+0.35, 0.0, +0.20, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),  # re-approach +X, lift slightly
        np.array([-0.35, 0.0, +0.20, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),  # re-approach -X, lift slightly
        np.array([0.0, +0.35, +0.20, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),  # re-approach +Y, lift slightly
        np.array([0.0, -0.35, +0.30, 0.0, 0.0, 0.0, +1.0], dtype=np.float32), # lift + open gripper to re-grasp!
    ]

    results = []
    t0 = time.time()

    for row in tasks_meta[args.task_start : args.task_end]:
        tid = int(row["task_index"])
        lang = row["task"].lower().strip()
        tname = lang.replace(" ", "_")
        bddl = f"/lfs1/users/hzpi/third_party/LIBERO-Plus/libero/libero/bddl_files/libero_goal/{tname}.bddl"
        init_f = f"/lfs1/users/hzpi/third_party/LIBERO-Plus/libero/libero/init_files/libero_goal/{tname}.pruned_init"
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
        init_states = torch.load(init_f, weights_only=False)
        n_run = min(args.n_init, len(init_states))

        for init_i in range(n_run):
            rng = np.random.default_rng(10000 + tid * 100 + init_i)
            env.reset()
            obs = env.set_init_state(init_states[init_i])
            for _ in range(10):
                obs, _, _, _ = env.step([0.0] * 6 + [-1.0])

            target_bid = find_free_target_body(env)
            p_tick = int(rng.integers(35, 55)) if args.perturb == "strong_push" else int(rng.integers(75, 105))
            p_dir = rng.normal(size=2); p_dir = p_dir / (np.linalg.norm(p_dir) + 1e-8)

            # 1. Rollout cleanly up to fork_tick = p_tick + 6 (right after perturbation finishes!)
            fork_tick = p_tick + 6
            prev_ee6 = None
            hist_fa, hist_fw, hist_st = deque(maxlen=9), deque(maxlen=9), deque(maxlen=9)
            action_queue = deque()
            step_cnt = 0
            early_succ = False
            replan_idx = 0

            while step_cnt < fork_tick:
                if step_cnt % 2 == 0 or len(hist_fa) == 0:
                    fa_cur, fw_cur = encode_obs_imgs(obs)
                    eef16, prev_ee6 = obs_to_eef16(obs, prev_ee6)
                    st_n = torch.from_numpy((eef16 - st_mean) / st_std).to(dev, dtype=dtype).unsqueeze(0)
                    if len(hist_fa) == 0:
                        for _ in range(9): hist_fa.append(fa_cur); hist_fw.append(fw_cur); hist_st.append(st_n)
                    else:
                        hist_fa.append(fa_cur); hist_fw.append(fw_cur); hist_st.append(st_n)
                if len(action_queue) == 0:
                    ch = sample_chunk(hist_fa, hist_fw, hist_st, tid, 20000 + tid * 1000 + init_i * 50 + replan_idx)
                    replan_idx += 1
                    for k in range(args.exec_steps): action_queue.append(ch[k])
                act = action_queue.popleft().copy()
                apply_strong_perturb(env, target_bid, args.perturb, step_cnt, p_tick, p_dir)
                act[6] = -1.0 if act[6] >= 0.5 else 1.0
                _, prev_ee6 = obs_to_eef16(obs, prev_ee6)
                obs, _, _, _ = env.step(act.tolist())
                step_cnt += 1
                if env.check_success():
                    early_succ = True
                    break

            if early_succ:
                results.append({"tid": tid, "init_i": init_i, "cov1": 1, "cov4": 1, "cov8": 1, "cand_succ": [1]*8})
                continue

            # 2. Save exact MuJoCo + history snapshot at fork_tick
            snap = snapshot_env(env)
            snap_hist = (list(hist_fa), list(hist_fw), list(hist_st), None if prev_ee6 is None else prev_ee6.copy())

            cand_succ = []
            for k in range(8):
                obs_k = restore_env(env, snap)
                h_fa = deque(snap_hist[0], maxlen=9)
                h_fw = deque(snap_hist[1], maxlen=9)
                h_st = deque(snap_hist[2], maxlen=9)
                p_ee6 = None if snap_hist[3] is None else snap_hist[3].copy()
                aq = deque()
                sc = fork_tick
                succ_k = False
                r_idx = 0

                # First intervention chunk at fork_tick
                ch0 = sample_chunk(h_fa, h_fw, h_st, tid, 30000 + tid * 1000 + init_i * 50 + k)
                if k >= 4:
                    off = geo_offsets[k - 4]
                    ch0[:8, :6] = np.clip(ch0[:8, :6] + off[:6], -1.0, 1.0)
                    if off[6] > 0.5:
                        ch0[:8, 6] = 1.0  # force open gripper in LeRobot convention
                    for m in range(8): aq.append(ch0[m])
                else:
                    for m in range(args.exec_steps): aq.append(ch0[m])

                while sc < args.max_steps:
                    if sc % 2 == 0:
                        fa_c, fw_c = encode_obs_imgs(obs_k)
                        eef16, p_ee6 = obs_to_eef16(obs_k, p_ee6)
                        st_n = torch.from_numpy((eef16 - st_mean) / st_std).to(dev, dtype=dtype).unsqueeze(0)
                        h_fa.append(fa_c); h_fw.append(fw_c); h_st.append(st_n)
                    if len(aq) == 0:
                        r_idx += 1
                        ch = sample_chunk(h_fa, h_fw, h_st, tid, 40000 + tid * 1000 + init_i * 50 + r_idx)
                        for m in range(args.exec_steps): aq.append(ch[m])
                    act = aq.popleft().copy()
                    act[6] = -1.0 if act[6] >= 0.5 else 1.0
                    _, p_ee6 = obs_to_eef16(obs_k, p_ee6)
                    obs_k, _, _, _ = env.step(act.tolist())
                    sc += 1
                    if env.check_success():
                        succ_k = True
                        break
                cand_succ.append(int(succ_k))
                # Early exit if cov1 already succeeded (saves half the time when greedy already works!)
                if k == 0 and succ_k:
                    cand_succ.extend([1] * 7)
                    break

            results.append({
                "tid": tid, "init_i": init_i,
                "cov1": cand_succ[0],
                "cov4": int(any(cand_succ[:4])),
                "cov8": int(any(cand_succ[:8])),
                "cand_succ": cand_succ,
            })
        env.close()
        t_rows = [r for r in results if r["tid"] == tid]
        print(f"[Phase1 {args.perturb}] tid={tid:02d}: Cov@1={np.mean([r['cov1'] for r in t_rows])*100:.0f}% | Cov@4={np.mean([r['cov4'] for r in t_rows])*100:.0f}% | Cov@8={np.mean([r['cov8'] for r in t_rows])*100:.0f}%", flush=True)

    c1 = float(np.mean([r['cov1'] for r in results]))
    c4 = float(np.mean([r['cov4'] for r in results]))
    c8 = float(np.mean([r['cov8'] for r in results]))
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps({"perturb": args.perturb, "cov1": c1, "cov4": c4, "cov8": c8, "wall_s": round(time.time()-t0,1), "episodes": results}, indent=2))
    print(f"PHASE1_DONE {args.perturb} [{args.task_start}:{args.task_end}]: Cov@1={c1*100:.1f}% | Cov@4={c4*100:.1f}% | Cov@8={c8*100:.1f}% ({len(results)} eps in {time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
