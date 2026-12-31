"""Frozen V2, FP32. Input is the original normalized CHW tile. No labels."""

from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent


def numerical_policy():
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    if (
        torch.is_autocast_enabled()
        or torch.backends.cudnn.allow_tf32
        or torch.backends.cuda.matmul.allow_tf32
    ):
        raise RuntimeError("Expected full FP32")


class V2:
    def __init__(self):
        self.device = "cuda"
        with np.load(ROOT / "assets/model_weights.npz", allow_pickle=False) as f:
            self.weights = {
                k: torch.from_numpy(np.asarray(f[k], dtype=np.float32)).to(self.device)
                for k in f.files
            }
        if sum(t.numel() for t in self.weights.values()) != 23409:
            raise ValueError("Unexpected V2 parameter count")

    def conv(self, x, key, pad=1):
        return F.conv2d(x, self.weights[key + ".weight"], self.weights[key + ".bias"], padding=pad)

    def block(self, x, name):
        return F.relu(self.conv(F.relu(self.conv(x, name + ".a")), name + ".b"))

    @torch.no_grad()
    def logits(self, tile):
        if (
            tile.ndim != 3
            or tile.dtype != np.float32
            or tile.shape[0] != 3
            or any(v % 4 for v in tile.shape[1:])
        ):
            raise ValueError("Invalid normalized tile")
        x = torch.from_numpy(np.ascontiguousarray(tile)).unsqueeze(0).to(self.device)
        a = self.block(x, "enc0")
        b = self.block(F.max_pool2d(a, 2), "enc1")
        c = self.block(F.max_pool2d(b, 2), "bottom")
        d = self.block(torch.cat((F.interpolate(c, scale_factor=2, mode="nearest"), b), 1), "dec1")
        e = self.block(torch.cat((F.interpolate(d, scale_factor=2, mode="nearest"), a), 1), "dec0")
        return self.conv(e, "head", 0)[0, 0].cpu().contiguous().numpy()
