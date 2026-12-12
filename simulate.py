"""LIBERO paired interventions. Run independent shards as separate processes."""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
root = Path(os.environ["LIBERO_ROOT"]).resolve()
sys.path.insert(0, str(root))
core = root / "libero/libero"
cfg = Path("tmp") / str(os.getpid())
cfg.mkdir(exist_ok=True, parents=True)
(cfg / "config.yaml").write_text(
    json.dumps(
        dict(
            benchmark_root=str(core),
            assets=str(core / "assets"),
            bddl_files=str(core / "bddl_files"),
            init_states=str(core / "init_files"),
            datasets=str(root / "datasets"),
        )
    )
)
os.environ["LIBERO_CONFIG_PATH"] = str(cfg.resolve())
import torch
from libero.libero.envs import OffScreenRenderEnv
from robosuite.utils.control_utils import orientation_error
from robosuite.utils.transform_utils import quat2mat

TASKS = {
    "cabinet": "put_the_wine_bottle_on_top_of_the_cabinet",
    "rack": "put_the_wine_bottle_on_the_rack",
}


def episode(env, state, task, fault, retry, probe=None):
    env.seed(42)
    env.reset()
    obs = env.set_init_state(state)
    sim = env.sim
    original = sim.model.geom_friction.copy()
    steps = 0

    def step(a):
        nonlocal obs, steps
        obs = env.step(list(a))[0]
        steps += 1

    def pos(k):
        return env.env.object_states_dict[k].get_geom_state()["pos"].copy()

    def eef():
        return obs["robot0_eef_pos"].copy()

    for _ in range(30):
        step([0] * 6 + [-1])
    rot = quat2mat(obs["robot0_eef_quat"])

    def action(x, grip, speed):
        r = orientation_error(rot, quat2mat(obs["robot0_eef_quat"]))
        return np.r_[
            np.clip((x - eef()) * 16, -speed, speed), np.clip(2 * r, -0.3, 0.3), grip
        ]

    def move(x, g, v=0.45, tol=0.006, hold=0):
        stable = 0
        for _ in range(180):
            stable = stable + 1 if np.linalg.norm(x - eef()) < tol else 0
            step(action(x, g, v))
            if stable >= 4:
                break
        for _ in range(hold):
            step(action(x, g, 0.2))

    obj = "wine_bottle_1"
    source = pos(obj)
    dest = pos(
        "wooden_cabinet_1_top_side" if task == "cabinet" else "wine_rack_1_top_region"
    )
    grasp = source + [0, 0, 0.16]
    high = np.r_[grasp[:2], 1.34]
    move(high, -1)
    move(grasp, -1, 0.2)
    move(eef(), -1 if fault == "delay" else 1, hold=21)
    rgb = []
    proprio = []
    delta = []
    cmds = []

    def observe():
        rgb.append(
            [
                sim.render(width=96, height=96, camera_name=c)[::-1].copy()
                for c in ("agentview", "robot0_eye_in_hand")
            ]
        )
        proprio.append(np.r_[eef(), obs["robot0_gripper_qpos"]])
        delta.append(pos(obj)[2] - source[2])

    observe()
    for t in range(32):
        if fault == "slick" and t == 8:
            sim.model.geom_friction[:, 0] = 0.01
        a = action(high, 1, 0.125 if task == "rack" else 0.25)
        cmds.append(a.copy())
        if fault == "delay" and t < 16:
            a[-1] = -1
        step(a)
        if (t + 1) % 8 == 0:
            observe()
    sim.model.geom_friction[:] = original
    checkpoint = steps
    if probe is not None:
        return probe(obs, sim, step, pos, source, eef, np.array(rgb))
    if task == "rack":
        return dict(
            rgb=np.array(rgb),
            proprio=np.array(proprio),
            delta=np.array(delta),
            commands=np.array(cmds),
            checkpoint=checkpoint,
        )
    if retry:
        move(eef(), -1, hold=24)
        move(grasp, -1, 0.15)
        move(eef(), 1, hold=21)
    move(high, 1, 0.25)
    rise = pos(obj)[2] - source[2]
    target = dest + [0, 0, 0.163]
    move(np.r_[target[:2], 1.34], 1, 0.3)
    move(target + [0, 0, 0.015], 1, 0.18)
    move(target, 1, 0.08, 0.003)
    move(eef(), -1, hold=20)
    move(np.r_[target[:2], 1.34], -1, 0.2)
    move(eef(), -1, hold=31)
    return dict(
        rgb=np.array(rgb),
        proprio=np.array(proprio),
        delta=np.array(delta),
        commands=np.array(cmds),
        rise=rise,
        success=int(env.check_success()),
        steps=steps,
        checkpoint=checkpoint,
        final=pos(obj),
        dest=dest,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=TASKS)
    p.add_argument("start", type=int)
    p.add_argument("stride", type=int)
    p.add_argument("--limit", type=int, default=50)
    p.add_argument("--out", default="runs")
    args = p.parse_args()
    stem = TASKS[args.task]
    states = torch.load(
        core / f"init_files/libero_goal/{stem}.pruned_init", weights_only=False
    )
    print("states", len(states), flush=True)
    d = Path(args.out)
    d.mkdir(parents=True, exist_ok=True)
    env = OffScreenRenderEnv(
        bddl_file_name=str(core / f"bddl_files/libero_goal/{stem}.bddl"),
        use_camera_obs=False,
        hard_reset=False,
        ignore_done=True,
    )
    try:
        for i in range(args.start, min(args.limit, len(states)), args.stride):
            for fault in ["clean", "slick", "delay"]:
                for retry in [0] if args.task == "rack" else [0, 1]:
                    path = d / f"{args.task}_{i:02}_{fault}_{retry}.npz"
                    if path.exists():
                        continue
                    record = episode(env, states[i], args.task, fault, retry)
                    np.savez_compressed(path, **record)
                    if args.task == "rack":
                        print(path, record["delta"].round(3), flush=True)
                        continue
                    print(
                        path,
                        record["delta"].round(3),
                        round(record["rise"], 3),
                        record["success"],
                        record["steps"],
                        record["final"].round(3),
                        record["dest"].round(3),
                        flush=True,
                    )
    finally:
        env.close()
