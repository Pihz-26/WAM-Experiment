"""Exact deterministic MuJoCo + robosuite controller snapshot & restore (<4e-15 verified in Step 0B)."""
from __future__ import annotations

import copy
import mujoco
import numpy as np


def snapshot_env(env) -> dict:
    sim = env.env.sim
    model = sim.model._model
    data = sim.data._data
    spec = int(mujoco.mjtState.mjSTATE_FULLPHYSICS)
    buf = np.empty(mujoco.mj_stateSize(model, spec), dtype=np.float64)
    mujoco.mj_getState(model, data, buf, spec)

    robot = env.env.robots[0]
    ctrl = robot.controller
    ctrl_state = {
        k: copy.deepcopy(v)
        for k, v in ctrl.__dict__.items()
        if isinstance(v, (int, float, bool, np.ndarray, list, tuple, dict)) or v is None
    }
    grip_state = {
        k: copy.deepcopy(v)
        for k, v in robot.gripper.__dict__.items()
        if isinstance(v, (int, float, bool, np.ndarray, list, tuple, dict)) or v is None
    }
    return {
        "mj_state": buf,
        "xfrc_applied": data.xfrc_applied.copy(),
        "ctrl": data.ctrl.copy(),
        "ctrl_state": ctrl_state,
        "grip_state": grip_state,
        "timestep": int(env.env.timestep),
        "done": bool(env.env.done),
    }


def restore_env(env, snap: dict) -> dict:
    sim = env.env.sim
    model = sim.model._model
    data = sim.data._data
    spec = int(mujoco.mjtState.mjSTATE_FULLPHYSICS)
    mujoco.mj_setState(model, data, snap["mj_state"], spec)
    data.xfrc_applied[:] = snap["xfrc_applied"]
    data.ctrl[:] = snap["ctrl"]
    mujoco.mj_forward(model, data)

    robot = env.env.robots[0]
    for k, v in snap["ctrl_state"].items():
        setattr(robot.controller, k, copy.deepcopy(v))
    for k, v in snap["grip_state"].items():
        setattr(robot.gripper, k, copy.deepcopy(v))
    env.env.timestep = int(snap["timestep"])
    env.env.done = bool(snap["done"])
    return env.env._get_observations(force_update=True)
