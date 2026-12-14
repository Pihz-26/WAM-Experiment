"""Evaluate C* (8-layer) + Qwen4 L39 + Paraphrase on Clean, Perturbed, and the EXACT 6 Held-Out Unseen Paraphrases."""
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
from models.flow_expert_r2 import LayerAlignedFlowExpert
from train.train_stage1_fast_path import build_frontend_step_from_cached
from eval.eval_stage1_pilot import obs_to_eef16, find_free_target_body
from libero.libero.envs import OffScreenRenderEnv


def pad_l39(feat: torch.Tensor, max_len: int = 32, dev: torch.device = torch.device("cuda:0")):
    L = min(feat.shape[0], max_len)
    buf = torch.zeros((1, 8, max_len, 2048), dtype=torch.bfloat16, device=dev)
    mask = torch.ones((1, max_len), dtype=torch.bool, device=dev)
    buf[0, :, :L, :] = feat[-L:].to(dev, dtype=torch.bfloat16).unsqueeze(0).expand(8, -1, -1)
    mask[0, :L] = False
    return buf, mask


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--perturb", choices=["clean", "pre_grasp_push", "paraphrase"], default="clean")
    ap.add_argument("--n-init", type=int, default=5)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--exec-steps", type=int, default=4)
    ap.add_argument("--ckpt-dir", default="/lfs1/users/hzpi/stream_reflect_vla/checkpoints_l39_para/cstar_l39_para_seed0")
    ap.add_argument("--para-pt", default="/lfs2/users/hzpi/datasets/dinov3_cache/libero_goal_qwen4_l39_para.pt")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    dtype = torch.bfloat16
    ck = torch.load(Path(args.ckpt_dir) / "best.pt", map_location="cpu", weights_only=True)
    norm_stats = torch.load(Path(args.ckpt_dir) / "norm_stats.pt", map_location="cpu", weights_only=True)
    pdata = torch.load(args.para_pt, map_location="cpu", weights_only=False)

    fe = DualCueTemporalFrontend(
        change_mode="correspondence", freeze_vision=True, grid_size=8, memory_mode="spatial_anchored", use_dustbin=True
    ).to(dev, dtype=dtype)
    fe.load_state_dict(ck["frontend"], strict=False); fe.eval()

    expert = LayerAlignedFlowExpert(
        action_dim=7, horizon=16, proprio_dim=16, vlm_dim=2048, mem_dim=1024, dim=768, depth=8
    ).to(dev, dtype=dtype)
    expert.load_state_dict(ck["expert"]); expert.eval()

    mean_img = torch.tensor([0.485, 0.456, 0.406], device=dev, dtype=dtype).view(1, 3, 1, 1)
    std_img = torch.tensor([0.229, 0.224, 0.225], device=dev, dtype=dtype).view(1, 3, 1, 1)
    st_mean, st_std = norm_stats["state_mean"].numpy(), norm_stats["state_std"].numpy()
    ac_mean, ac_std = norm_stats["action_mean"].to(dev, dtype=dtype), norm_stats["action_std"].to(dev, dtype=dtype)

    @torch.no_grad()
    def encode_obs_imgs(obs: dict):
        ag = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        wr = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
        ta = (torch.from_numpy(ag).to(dev).permute(2, 0, 1).unsqueeze(0).to(dtype).div_(255.0) - mean_img) / std_img
        tw = (torch.from_numpy(wr).to(dev).permute(2, 0, 1).unsqueeze(0).to(dtype).div_(255.0) - mean_img) / std_img
        return fe.encode_dual_cameras(ta, tw)

    eval_specs = []
    if args.perturb == "paraphrase":
        for tid, plist in sorted(pdata["test_feats"].items()):
            orig_lang = pdata["train_feats"][tid][0][0].lower().strip()
            for ptext, pfeat in plist:
                sem_b, mask_b = pad_l39(pfeat, max_len=32, dev=dev)
                eval_specs.append((tid, orig_lang, ptext, sem_b, mask_b))
    else:
        for tid in range(10):
            orig_lang, feat = pdata["train_feats"][tid][0]
            sem_b, mask_b = pad_l39(feat, max_len=32, dev=dev)
            eval_specs.append((tid, orig_lang.lower().strip(), orig_lang.lower().strip(), sem_b, mask_b))

    results, latencies_ms = [], []
    for tid, orig_lang, label, sem_b, mask_b in eval_specs:
        tname = orig_lang.replace(" ", "_")
        bddl = f"/lfs1/users/hzpi/third_party/LIBERO-Plus/libero/libero/bddl_files/libero_goal/{tname}.bddl"
        init_f = f"/lfs1/users/hzpi/third_party/LIBERO-Plus/libero/libero/init_files/libero_goal/{tname}.pruned_init"
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
        init_states = torch.load(init_f, weights_only=False)
        n_run = min(args.n_init, len(init_states))

        succ_cnt = 0
        for init_i in range(n_run):
            rng = np.random.default_rng(10000 + tid * 100 + init_i)
            torch.manual_seed(20000 + tid * 100 + init_i)
            torch.cuda.manual_seed_all(20000 + tid * 100 + init_i)
            env.reset()
            obs = env.set_init_state(init_states[init_i])
            for _ in range(10):
                obs, _, _, _ = env.step([0.0] * 6 + [-1.0])

            target_bid = find_free_target_body(env)
            perturb_tick = int(rng.integers(35, 65))
            perturb_dir = rng.normal(size=2)
            perturb_dir = perturb_dir / (np.linalg.norm(perturb_dir) + 1e-8)

            prev_ee6 = None
            hist_fa, hist_fw, hist_st = deque(maxlen=9), deque(maxlen=9), deque(maxlen=9)
            action_queue = deque()
            success = False
            step_cnt = 0

            while step_cnt < args.max_steps:
                if step_cnt % 2 == 0 or len(hist_fa) == 0:
                    fa_cur, fw_cur = encode_obs_imgs(obs)
                    eef16, prev_ee6 = obs_to_eef16(obs, prev_ee6)
                    st_norm = torch.from_numpy((eef16 - st_mean) / st_std).to(dev, dtype=dtype).unsqueeze(0)
                    if len(hist_fa) == 0:
                        for _ in range(9):
                            hist_fa.append(fa_cur); hist_fw.append(fw_cur); hist_st.append(st_norm)
                    else:
                        hist_fa.append(fa_cur); hist_fw.append(fw_cur); hist_st.append(st_norm)

                if len(action_queue) == 0:
                    t_inf0 = time.perf_counter()
                    h_fa_l, h_fw_l, h_st_l = list(hist_fa), list(hist_fw), list(hist_st)
                    pick = [0, 4, 7, 8]
                    fa_seq = torch.stack([h_fa_l[i] for i in pick], dim=1)
                    fw_seq = torch.stack([h_fw_l[i] for i in pick], dim=1)
                    st_seq = torch.stack([h_st_l[i] for i in pick], dim=1)
                    with torch.no_grad():
                        h_t = build_frontend_step_from_cached(fe, fa_seq, fw_seq, st_seq)["h_t"]
                        st_curr = st_seq[:, -1]
                        st_delta = st_seq[:, -1] - st_seq[:, -2]
                        chunk_norm = expert.sample_chunk(sem_b, mask_b, st_curr, st_delta, h_t, num_steps=8)
                        chunk = (chunk_norm * ac_std + ac_mean)[0].float().cpu().numpy()
                    latencies_ms.append((time.perf_counter() - t_inf0) * 1000.0)
                    for k in range(args.exec_steps):
                        action_queue.append(chunk[k])

                act = action_queue.popleft()
                data = env.env.sim.data._data
                if args.perturb == "pre_grasp_push" and target_bid is not None:
                    if perturb_tick <= step_cnt < perturb_tick + 3:
                        mass = float(env.env.sim.model._model.body_mass[target_bid])
                        data.xfrc_applied[target_bid, :2] = perturb_dir * (4.0 * max(mass, 0.05))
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
            succ_cnt += int(success)
            results.append({"task_index": tid, "label": label, "init_i": init_i, "success": int(success), "steps": step_cnt})
        env.close()
        print(f"[Eval] C*+L39+Para {args.perturb} | tid={tid:02d} ({label[:38]}): SR={succ_cnt/n_run*100:.0f}% ({succ_cnt}/{n_run})", flush=True)

    sr = float(np.mean([r["success"] for r in results]))
    p50 = float(np.percentile(latencies_ms, 50))
    p95 = float(np.percentile(latencies_ms, 95))
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps({"perturb": args.perturb, "sr": sr, "p50_ms": p50, "p95_ms": p95, "episodes": results}, indent=2))
    s_ok = sum(r["success"] for r in results)
    print(f"EVAL_DONE C*+L39+Para {args.perturb}: SR={sr*100:.1f}% ({s_ok}/{len(results)}) | P50={p50:.1f}ms P95={p95:.1f}ms", flush=True)


if __name__ == "__main__":
    main()
