"""Paired receding-horizon check starting from unmodified LIBERO resets."""

from simulate import TASKS, OffScreenRenderEnv, Path, core, np, os, sys, torch

sys.path.insert(0, os.environ["DREAMWAM_ROOT"])
from dreamwam.config import load_release_config
from dreamwam.evaluation.rollout import _libero_images, _robot_state
from dreamwam.policy import build_policy


def play(i, slip, shared):
    env.seed(42)
    env.reset()
    obs = env.set_init_state(states[i])
    for _ in range(30):
        obs = env.step([0] * 6 + [-1])[0]

    def xyz():
        return (
            env.env.object_states_dict["wine_bottle_1"].get_geom_state()["pos"].copy()
        )

    origin = xyz()
    sim = env.sim
    base = sim.model.geom_friction.copy()
    event = -1
    trace = []
    chunks = []
    flags = []
    try:
        for t in range(0, 200, 10):
            if slip and event < 0 and t // 10 < len(shared):
                actions = shared[t // 10]
            else:
                obs = obs.copy()
                for cam in ("agentview", "robot0_eye_in_hand"):
                    obs[cam + "_image"] = sim.render(
                        width=256, height=256, camera_name=cam
                    )
                actions = model.predict_action(
                    images=_libero_images(obs),
                    state=_robot_state(obs),
                    instruction="put the wine bottle on top of the cabinet",
                )
            chunks.append(actions)
            for a in actions[:10]:
                if event < 0 and xyz()[2] - origin[2] >= 0.02:
                    event = len(trace)
                if slip and event >= 0:
                    if len(trace) == event:
                        sim.model.geom_friction[:, 0] = 0.01
                    if len(trace) == event + 24:
                        sim.model.geom_friction[:] = base
                obs = env.step(a.tolist())[0]
                trace.append(np.r_[xyz() - origin, _robot_state(obs)])
                flags.append(int(env.check_success()))
                if flags[-1]:
                    break
            if flags[-1]:
                break
    finally:
        sim.model.geom_friction[:] = base
    print(i, slip, event, len(trace), flags[-1], flush=True)
    return dict(
        chunks=np.array(chunks),
        trace=np.array(trace),
        success=np.array(flags),
        event=event,
    )


if __name__ == "__main__":
    d = Path("onpolicy").resolve()
    d.mkdir(exist_ok=True)
    os.chdir(os.environ["DREAMWAM_ROOT"])
    torch.set_num_threads(6)
    torch.manual_seed(42)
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
    model = build_policy(
        load_release_config("configs/dreamwam_joint.yaml"),
        device="cuda",
        text_device="cpu",
        cache_text_context=True,
    )
    try:
        for i in range(1, 50, 2):
            pair = []
            for slip in [0, 1]:
                f = d / f"{i:02}_{slip}.npz"
                if not f.exists():
                    np.savez_compressed(
                        f, **play(i, slip, pair[0]["chunks"] if slip else [])
                    )
                pair.append(dict(np.load(f)))
            e = int(pair[0]["event"])
            assert pair[1]["event"] == e
            assert np.array_equal(pair[0]["trace"][:e], pair[1]["trace"][:e])
    finally:
        env.close()
