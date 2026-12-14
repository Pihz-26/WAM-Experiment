"""Closed-loop LIBERO-Plus evaluator for Stage 1 Pilot (Clean + Mid-Execution Perturbations)."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/lfs1/users/hzpi/stream_reflect_vla")
from models.temporal_frontend import DualCueTemporalFrontend
from models.deep_refresh import FourStreamDeepRefreshAdapter
from models.flow_expert import FlowActionExpert
from models.qwen4_snapshot import Qwen4SnapshotEngine
from train.train_stage1_fast_path import MatchedSmallReadout, build_frontend_step_from_cached

from libero.libero import benchmark
from libero.libero.envs import OffScreenRenderEnv


def quat_to_axis_angle(quat: np.ndarray) -> np.ndarray:
    """Convert robosuite (x, y, z, w) quaternion -> (3,) axis-angle."""
    q = quat.astype(np.float64)
    q = q / (np.linalg.norm(q) + 1e-12)
    w = np.clip(q[3], -1.0, 1.0)
    angle = 2.0 * np.arccos(w)
    s = np.sqrt(max(1.0 - w * w, 0.0))
    if s < 1e-6:
        return np.zeros(3, dtype=np.float32)
    return (q[:3] / s * angle).astype(np.float32)


def axis_angle_to_rot6d_single(aa: np.ndarray) -> np.ndarray:
    theta = float(np.linalg.norm(aa))
    axis = np.array([1.0, 0.0, 0.0]) if theta < 1e-6 else (aa / theta)
    kx, ky, kz = axis
    c, s = np.cos(theta), np.sin(theta)
    v = 1.0 - c
    return np.array([
        kx * kx * v + c, ky * kx * v + kz * s, kz * kx * v - ky * s,
        kx * ky * v - kz * s, ky * ky * v + c, kz * ky * v + kx * s,
    ], dtype=np.float32)


def obs_to_eef16(obs: dict, prev_ee6: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    pos = obs["robot0_eef_pos"].astype(np.float32)
    aa = quat_to_axis_angle(obs["robot0_eef_quat"])
    ee6 = np.concatenate([pos, aa], axis=0)
    rot6d = axis_angle_to_rot6d_single(aa)
    if prev_ee6 is None:
        lin_vel = np.zeros(3, dtype=np.float32)
        ang_vel = np.zeros(3, dtype=np.float32)
    else:
        lin_vel = (pos - prev_ee6[:3]) * 20.0
        ang_vel = (aa - prev_ee6[3:6]) * 20.0
    gq = obs["robot0_gripper_qpos"].astype(np.float32)
    gw = np.array([abs(gq[0]) + abs(gq[1])], dtype=np.float32)
    return np.concatenate([pos, rot6d, lin_vel, ang_vel, gw], axis=0), ee6


def find_free_target_body(env) -> int | None:
    model = env.env.sim.model._model
    for bid in range(1, model.nbody):
        name = model.body(bid).name.lower()
        if any(k in name for k in ("bowl", "plate", "cream_cheese", "wine_bottle", "moka", "soup", "box")):
            if "robot" not in name and "table" not in name and "cabinet" not in name:
                return bid
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["A", "B", "C", "D"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-init", type=int, default=5, help="Init states per task (10 tasks x n_init)")
    ap.add_argument("--perturb", choices=["clean", "pre_grasp_push", "post_grasp_slip"], default="clean")
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--exec-steps", type=int, default=2, help="Execute 2 steps @ 20Hz = 10Hz replan")
    ap.add_argument("--ckpt-root", default="/lfs1/users/hzpi/stream_reflect_vla/checkpoints")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    dtype = torch.bfloat16
    ckpt_dir = Path(args.ckpt_root) / f"arm_{args.arm}_seed{args.seed}"
    ck = torch.load(ckpt_dir / "best.pt", map_location="cpu", weights_only=True)
    norm_stats = torch.load(ckpt_dir / "norm_stats.pt", map_location="cpu", weights_only=True)

    change_mode = {"A": "current_only", "B": "direct_diff", "C": "correspondence", "D": "correspondence"}[args.arm]
    use_qwen4 = (args.arm == "D")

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
            prompt = f"Task: {tm_row['task']}. Plan: execute smooth closed-loop 6-DoF manipulation."
            ids = tok(prompt, return_tensors="pt").input_ids
            task_snapshots[tid] = engine.build_prefix_snapshot(ids, version=0, k_plan=16)
    else:
        dev_in = torch.device("cuda:0")
        dev_out = torch.device("cuda:0")
        g_task = torch.Generator().manual_seed(12345)
        for tm_row in tasks_meta:
            tid = int(tm_row["task_index"])
            task_snapshots[tid] = torch.randn(1, 16, 2048, generator=g_task).to(dev_in, dtype=dtype) * 0.05

    fe = DualCueTemporalFrontend(change_mode=change_mode, freeze_vision=True, grid_size=int(ck.get("grid_size", 8)), memory_mode=str(ck.get("memory_mode", "free_perceiver")), use_dustbin=bool(ck.get("use_dustbin", False))).to(dev_in, dtype=dtype)
    fe.load_state_dict(ck["frontend"], strict=False)
    fe.eval()

    if use_qwen4:
        readout = FourStreamDeepRefreshAdapter(num_queries=16, hidden_size=2048, hc_count=4, mem_dim=1024).to(dev_in, dtype=dtype)
    else:
        readout = MatchedSmallReadout(num_queries=16, hidden_size=2048, mem_dim=1024).to(dev_in, dtype=dtype)
    readout.load_state_dict(ck["readout"])
    readout.eval()

    expert = FlowActionExpert(
        action_dim=7, horizon=16, proprio_dim=16, vlm_dim=2048, mem_dim=1024, dim=768, depth=8, use_direct_mem=True, dit_mode=str(ck.get("dit_mode", "concat"))
    ).to(dev_out, dtype=dtype)
    expert.load_state_dict(ck["expert"])
    expert.eval()

    mean_img = torch.tensor([0.485, 0.456, 0.406], device=dev_in, dtype=dtype).view(1, 3, 1, 1)
    std_img = torch.tensor([0.229, 0.224, 0.225], device=dev_in, dtype=dtype).view(1, 3, 1, 1)
    st_mean = norm_stats["state_mean"].numpy()
    st_std = norm_stats["state_std"].numpy()
    ac_mean = norm_stats["action_mean"].to(dev_out, dtype=dtype)
    ac_std = norm_stats["action_std"].to(dev_out, dtype=dtype)

    @torch.no_grad()
    def encode_obs_imgs(obs: dict):
        # Note: robosuite renders vertically flipped images vs standard LeRobot dataset; flip [::-1] matches OpenVLA/LeRobot!
        ag = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        wr = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
        ta = torch.from_numpy(ag).to(dev_in).permute(2, 0, 1).unsqueeze(0).to(dtype).div_(255.0)
        tw = torch.from_numpy(wr).to(dev_in).permute(2, 0, 1).unsqueeze(0).to(dtype).div_(255.0)
        ta = (ta - mean_img) / std_img
        tw = (tw - mean_img) / std_img
        return fe.encode_dual_cameras(ta, tw)

    # Load exact clean standard libero_goal BDDL + pruned_init (no LIBERO-Plus table perturbations)
    task_map = []
    for tm_row in tasks_meta:
        tid = int(tm_row["task_index"])
        lang = tm_row["task"].lower().strip()
        tname = lang.replace(" ", "_")
        bddl = f"/lfs1/users/hzpi/third_party/LIBERO-Plus/libero/libero/bddl_files/libero_goal/{tname}.bddl"
        init_f = f"/lfs1/users/hzpi/third_party/LIBERO-Plus/libero/libero/init_files/libero_goal/{tname}.pruned_init"
        assert os.path.exists(bddl) and os.path.exists(init_f), f"Missing clean task files: {bddl}"
        task_map.append((tid, lang, bddl, init_f))

    results = []
    latencies_ms = []
    t_eval0 = time.time()

    for tid, lang, bddl, init_f in task_map:
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
        init_states = torch.load(init_f, weights_only=False)
        n_run = min(args.n_init, len(init_states))

        for init_i in range(n_run):
            rng = np.random.default_rng(10000 + tid * 100 + init_i)
            torch.manual_seed(20000 + tid * 100 + init_i)
            torch.cuda.manual_seed_all(20000 + tid * 100 + init_i)
            env.reset()
            obs = env.set_init_state(init_states[init_i])
            for _ in range(10):
                obs, _, _, _ = env.step([0.0] * 6 + [-1.0])

            target_bid = find_free_target_body(env)
            perturb_tick = int(rng.integers(35, 65)) if args.perturb == "pre_grasp_push" else int(rng.integers(90, 140))
            perturb_dir = rng.normal(size=2)
            perturb_dir = perturb_dir / (np.linalg.norm(perturb_dir) + 1e-8)

            win_mode = str(ck.get("window_mode", "uniform_300ms"))
            prev_ee6 = None
            hist_fa, hist_fw, hist_st = deque(maxlen=9), deque(maxlen=9), deque(maxlen=9)
            action_queue = deque()
            success = False
            step_cnt = 0

            while step_cnt < args.max_steps:
                # Sample at exact 10Hz (every 2 sim ticks) into 9-frame ring buffer covering 800ms
                if step_cnt % 2 == 0 or len(hist_fa) == 0:
                    fa_cur, fw_cur = encode_obs_imgs(obs)
                    eef16, prev_ee6 = obs_to_eef16(obs, prev_ee6)
                    st_norm = torch.from_numpy((eef16 - st_mean) / st_std).to(dev_in, dtype=dtype).unsqueeze(0)
                    if len(hist_fa) == 0:
                        for _ in range(9):
                            hist_fa.append(fa_cur); hist_fw.append(fw_cur); hist_st.append(st_norm)
                    else:
                        hist_fa.append(fa_cur); hist_fw.append(fw_cur); hist_st.append(st_norm)

                if len(action_queue) == 0:
                    t_inf0 = time.perf_counter()
                    h_fa_l, h_fw_l, h_st_l = list(hist_fa), list(hist_fw), list(hist_st)
                    pick = [0, 4, 7, 8] if win_mode == "multiscale_800ms" else [5, 6, 7, 8]
                    fa_seq = torch.stack([h_fa_l[i] for i in pick], dim=1)
                    fw_seq = torch.stack([h_fw_l[i] for i in pick], dim=1)
                    st_seq = torch.stack([h_st_l[i] for i in pick], dim=1)

                    with torch.no_grad():
                        fe_out = build_frontend_step_from_cached(fe, fa_seq, fw_seq, st_seq)
                        h_t = fe_out["h_t"]
                        if use_qwen4:
                            snap = task_snapshots[tid]
                            h_entry = readout(snap.plan_embed, h_t)
                            e_deep = engine.replay_top_layers(h_entry, snap)
                        else:
                            e_deep = readout(task_snapshots[tid], h_t).to(dev_out)
                        st_curr = st_seq[:, -1].to(dev_out)
                        st_delta = (st_seq[:, -1] - st_seq[:, -2]).to(dev_out)
                        chunk_norm = expert.sample_chunk(e_deep, st_curr, st_delta, committed_prefix=None, h_mem=h_t.to(dev_out), num_steps=8)
                        chunk = (chunk_norm * ac_std + ac_mean)[0].float().cpu().numpy()
                    latencies_ms.append((time.perf_counter() - t_inf0) * 1000.0)
                    for k in range(args.exec_steps):
                        action_queue.append(chunk[k])

                act = action_queue.popleft()
                # Inject mid-execution perturbation if scheduled
                data = env.env.sim.data._data
                if args.perturb != "clean" and target_bid is not None:
                    if perturb_tick <= step_cnt < perturb_tick + 3:
                        mass = float(env.env.sim.model._model.body_mass[target_bid])
                        acc = 4.0 if args.perturb == "pre_grasp_push" else 6.0
                        data.xfrc_applied[target_bid, :2] = perturb_dir * (acc * max(mass, 0.05))
                    elif step_cnt == perturb_tick + 3:
                        data.xfrc_applied[target_bid, :3] = 0.0

                act_exec = act.copy()
                act_exec[6] = -1.0 if act_exec[6] >= 0.5 else 1.0
                _, prev_ee6 = obs_to_eef16(obs, prev_ee6)
                obs, _, _, _ = env.step(act_exec.tolist())
                step_cnt += 1
                if env.check_success():
                    success = True
                    break

            results.append({"task_index": tid, "init_i": init_i, "success": int(success), "steps": step_cnt})
        env.close()
        task_sr = np.mean([r["success"] for r in results if r["task_index"] == tid])
        print(f"[Eval] Arm={args.arm} s={args.seed} {args.perturb} | task {tid:02d} ({lang[:32]}): SR={task_sr*100:.0f}%", flush=True)

    overall_sr = float(np.mean([r["success"] for r in results]))
    p50_lat = float(np.percentile(latencies_ms, 50)) if latencies_ms else 0.0
    p95_lat = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0
    summary = {
        "arm": args.arm,
        "seed": args.seed,
        "perturb": args.perturb,
        "n_episodes": len(results),
        "success_rate": overall_sr,
        "p50_ms": round(p50_lat, 2),
        "p95_ms": round(p95_lat, 2),
        "wall_s": round(time.time() - t_eval0, 1),
        "episodes": results,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(summary, indent=2))
    print(f"EVAL_DONE Arm={args.arm} seed={args.seed} {args.perturb}: SR={overall_sr*100:.1f}% ({sum(r['success'] for r in results)}/{len(results)}) | P50={p50_lat:.1f}ms P95={p95_lat:.1f}ms", flush=True)


if __name__ == "__main__":
    main()
