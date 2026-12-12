"""Cross the two observed RGB pairs with the two robot states; no simulator labels."""

import inspect
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

root = Path.cwd()
base = Path(os.environ["DREAMWAM_ROOT"]).resolve()
sys.path.insert(0, str(base))
os.chdir(base)
from dreamwam.config import load_release_config
from dreamwam.policy import build_policy

torch.set_num_threads(6)
torch.manual_seed(42)
cfg = load_release_config("configs/dreamwam_joint.yaml")
args = (
    {"cache_text_context": True}
    if "cache_text_context" in inspect.signature(build_policy).parameters
    else {}
)
model = build_policy(cfg, device="cuda", text_device="cpu", **args)
out = root / "actions"
out.mkdir(exist_ok=True)
for a, b in [
    ("clean", "clean"),
    ("slick", "slick"),
    ("clean", "slick"),
    ("slick", "clean"),
]:
    for i in range(1, 50, 2):
        path = out / f"{i:02}_{a}_{b}.npy"
        if path.exists():
            continue
        img = np.load(root / f"inputs/{i:02}_{a}.npz")
        state = np.load(root / f"inputs/{i:02}_{b}.npz")["state"]
        t = time.time()
        act = model.predict_action(
            images={k: img[k] for k in ["agentview", "wrist"]},
            state=state,
            instruction="put the wine bottle on top of the cabinet",
        )
        assert act.shape == (32, 7)
        np.save(path, act)
        print(
            path.name,
            act[:10, :3].mean(0),
            act[:, 6].min(),
            round(time.time() - t, 2),
            flush=True,
        )
