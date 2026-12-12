"""Cache frozen DINOv2-S/14 representations at 224 px."""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel


@torch.inference_mode()
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = (
        AutoModel.from_pretrained(
            "facebook/dinov2-small", revision="ed25f3a31f01632728cabb09d1542f84ab7b0056"
        )
        .eval()
        .to(device)
    )
    d = Path("features")
    d.mkdir(exist_ok=True)
    for p in sorted(Path("runs").glob("*_0.npz")):
        out = d / p.name
        if out.exists():
            continue
        try:
            with np.load(p) as z:
                x = torch.tensor(z["rgb"], device=device, dtype=torch.float32)
        except Exception:
            if p.stat().st_size == 0:
                continue
            raise
        x = x.flatten(0, 1).permute(0, 3, 1, 2) / 255.0
        x = F.interpolate(
            x, size=(224, 224), mode="bicubic", align_corners=False
        ).clamp(0, 1)
        x = (
            x - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        ) / x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        y = model(pixel_values=x).last_hidden_state
        patch = y[:, 1:].reshape(10, 4, 4, 4, 4, 384).mean((2, 4))
        np.savez(
            out,
            cls=y[:, 0].cpu().numpy().reshape(5, 2, -1),
            patch=patch.cpu().numpy().reshape(5, 2, -1),
        )


if __name__ == "__main__":
    main()
