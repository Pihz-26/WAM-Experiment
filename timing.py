"""Privileged switch-time sweep. Cannot be used as a deployable controller."""

import time

from simulate import TASKS, OffScreenRenderEnv, Path, core, np, sys, torch


def sweep(i):
    f = Path(f"onpolicy/{i:02}_1.npz")
    while not f.exists():
        if "--watch" not in sys.argv:
            raise FileNotFoundError(f)
        time.sleep(3)
    x = np.load(f)
    e = int(x["event"])
    assert e >= 0
    act = x["chunks"][:, :10].reshape(-1, 7)
    recorded = x["trace"]
    traj = {}
    for delay in [0, 2, 4, 8, 16]:
        env.seed(42)
        env.reset()
        env.set_init_state(states[i])
        for _ in range(30):
            env.step([0] * 6 + [-1])

        def xyz():
            return (
                env.env.object_states_dict["wine_bottle_1"]
                .get_geom_state()["pos"]
                .copy()
            )

        origin = xyz()
        fr = env.sim.model.geom_friction.copy()
        rows = []
        try:
            for k in range(e + 24):
                if k == e:
                    env.sim.model.geom_friction[:, 0] = 0.01
                env.step(act[k].tolist() if k < e + delay else [0] * 6 + [-1])
                rows.append(xyz() - origin)
        finally:
            env.sim.model.geom_friction[:] = fr
        assert np.array_equal(rows[: e + delay], recorded[: e + delay, :3])
        traj[str(delay)] = np.array(rows)
    np.savez_compressed(f"timing/{i:02}.npz", **traj)
    print(
        i,
        [round(100 * np.linalg.norm(v[-1, :2]), 2) for v in traj.values()],
        flush=True,
    )


if __name__ == "__main__":
    Path("timing").mkdir(exist_ok=True)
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
            if not Path(f"timing/{i:02}.npz").exists():
                sweep(i)
    finally:
        env.close()
