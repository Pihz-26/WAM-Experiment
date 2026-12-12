"""Evaluate a causal aperture trigger by replaying only the observed action prefix."""

import time

from simulate import TASKS, OffScreenRenderEnv, Path, core, np, sys, torch


def alarm(trace, actions):
    z = trace[:, 5]
    valid = (
        (trace[:, -2] - trace[:, -1] < 0.010)
        & (actions[:, -1] > 0)
        & (z - np.minimum.accumulate(z) > 0.02)
    )
    hits = np.flatnonzero(valid)
    return int(hits[0]) + 1 if hits.size else 10000


def run(i, slip):
    path = Path(f"onpolicy/{i:02}_{slip}.npz")
    if not path.exists():
        return False
    a = dict(np.load(path))
    tr = a["trace"]
    act = a["chunks"][:, :10].reshape(-1, 7)[: len(tr)]
    e = int(a["event"])
    if e < 0 or e + 24 > len(tr):
        raise ValueError(path)
    trigger = alarm(tr, act)
    end = e + 24
    assert trigger >= e
    records = dict(event=e, alarm=trigger, normal=tr[:end, :3])
    for key, when in [("fast", trigger), ("boundary", ((trigger + 9) // 10) * 10)]:
        if when >= end:
            records[key] = records["normal"]
            continue
        env.seed(42)
        env.reset()
        obs = env.set_init_state(states[i])
        for _ in range(30):
            obs = env.step([0] * 6 + [-1])[0]

        def pos():
            return (
                env.env.object_states_dict["wine_bottle_1"]
                .get_geom_state()["pos"]
                .copy()
            )

        origin = pos()
        fr = env.sim.model.geom_friction.copy()
        track = []
        try:
            for k in range(end):
                if slip and k == e:
                    env.sim.model.geom_friction[:, 0] = 0.01
                cmd = act[k].tolist() if k < when else [0] * 6 + [-1]
                obs = env.step(cmd)[0]
                track.append(pos() - origin)
                if k < when:
                    assert np.array_equal(track[-1], tr[k, :3])
                    assert np.allclose(
                        obs["robot0_gripper_qpos"], tr[k, -2:], atol=1e-7
                    )
        finally:
            env.sim.model.geom_friction[:] = fr
        records[key] = np.array(track)
    np.savez_compressed(f"brakes/{path.name}", **records)
    print(
        path.name,
        e,
        trigger,
        [
            round(np.linalg.norm(records[k][-1, :2]) * 100, 2)
            for k in ["normal", "fast", "boundary"]
        ],
        flush=True,
    )
    return True


if __name__ == "__main__":
    Path("brakes").mkdir(exist_ok=True)
    stem = TASKS["cabinet"]
    states = torch.load(
        core / f"init_files/libero_goal/{stem}.pruned_init", weights_only=False
    )
    env = OffScreenRenderEnv(
        bddl_file_name=str(core / f"bddl_files/libero_goal/{stem}.bddl"),
        use_camera_obs=False,
        hard_reset=False,
        ignore_done=True,
    )
    try:
        for i in range(1, 50, 2):
            for slip in [0, 1]:
                if Path(f"brakes/{i:02}_{slip}.npz").exists():
                    continue
                while not run(i, slip):
                    if "--watch" not in sys.argv:
                        raise FileNotFoundError("Run onpolicy.py first")
                    time.sleep(3)
    finally:
        env.close()
