"""Export matched observations or execute the saved full DreamWAM chunk."""

from simulate import TASKS, OffScreenRenderEnv, Path, core, episode, np, os, sys, torch

sys.path.insert(0, os.environ["DREAMWAM_ROOT"])
from dreamwam.evaluation.rollout import _libero_images, _robot_state


def run(i, fault):
    key = f"{i:02}_{fault}"
    out = Path("inputs" if not execute else "executed") / (key + ".npz")
    if out.exists():
        return

    def probe(obs, sim, step, pos, source, eef, rgb):
        assert np.array_equal(rgb, np.load(f"runs/cabinet_{key}_0.npz")["rgb"])
        obs = obs.copy()
        for cam in ("agentview", "robot0_eye_in_hand"):
            obs[cam + "_image"] = sim.render(width=256, height=256, camera_name=cam)
        images = _libero_images(obs)
        state = _robot_state(obs)
        if not execute:
            return dict(**images, state=state)
        saved = np.load(f"inputs/{key}.npz")
        for k, v in dict(**images, state=state).items():
            assert np.array_equal(v, saved[k])
        trace = []
        for a in np.load(f"actions/{i:02}_{fault}_{fault}.npy"):
            step(a)
            trace.append(np.r_[eef(), pos("wine_bottle_1") - source])
        return dict(trace=np.array(trace), eef0=state[:3])

    r = episode(env, states[i], "cabinet", fault, 0, probe)
    np.savez_compressed(out, **r)
    print(out, flush=True)


if __name__ == "__main__":
    execute = sys.argv[1] == "execute"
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
    Path("executed" if execute else "inputs").mkdir(exist_ok=True)
    try:
        for i in range(int(sys.argv[2]), 50, int(sys.argv[3])):
            for fault in ["clean", "slick"]:
                run(i, fault)
    finally:
        env.close()
