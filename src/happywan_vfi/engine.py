"""RIFE v4.25 frame interpolation (Practical-RIFE, MIT).

The network code is vendored in ``happywan_vfi.rife``; the weights (``flownet.pkl``) are fetched by
setup and checked against the size and sha256 pinned in ``setup/third_party.json``.
"""
import hashlib
from pathlib import Path

import numpy as np

from . import paths


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check_weights(weights_dir: Path, verify_hash: bool = True) -> list[str]:
    """Return a list of problems (empty when the weight files are present and match the pins)."""
    problems = []
    for name, meta in paths.weight_files().items():
        p = weights_dir / name
        if not p.is_file():
            problems.append(f"missing {p}")
        elif p.stat().st_size != meta["size"]:
            problems.append(f"size mismatch {p}")
        elif verify_hash and sha256(p) != meta["sha256"]:
            problems.append(f"sha256 mismatch {p}")
    return problems


# flownet.pkl also stores training-only modules (distillation teacher, time encoder) that inference never uses
TRAINING_ONLY = ("teacher.", "caltime.")


def load_state(path: Path) -> dict:
    """Load flownet.pkl without unpickling arbitrary objects, drop the DataParallel ``module.`` prefix and
    the training-only modules. Everything else is loaded strictly."""
    import torch
    sd = torch.load(str(path), map_location="cpu", weights_only=True)
    sd = {k[len("module."):] if k.startswith("module.") else k: v for k, v in sd.items()}
    return {k: v for k, v in sd.items() if not k.startswith(TRAINING_ONLY)}


class RifeVFI:
    def __init__(self, device: str = "cuda:0", weights_dir: str | None = None, scale: float = 1.0,
                 fp16: bool = False, verify_hash: bool = True):
        import torch
        from .rife.ifnet import IFNet

        if scale not in (0.25, 0.5, 1.0, 2.0, 4.0):
            raise ValueError("scale must be one of 0.25, 0.5, 1, 2, 4")
        wdir = paths.weights_dir(weights_dir)
        problems = check_weights(wdir, verify_hash)
        if problems:
            raise FileNotFoundError("RIFE weights not ready: " + "; ".join(problems))
        self.torch = torch
        self.device = torch.device(device)
        if self.device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is not available; pass --device cpu to run slowly on the CPU")
            torch.cuda.set_device(self.device)
            torch.backends.cudnn.benchmark = True
        self.fp16 = fp16 and self.device.type == "cuda"
        self.scale = scale
        self.scale_list = [16 / scale, 8 / scale, 4 / scale, 2 / scale, 1 / scale]
        self.align = max(128, int(128 / scale))
        net = IFNet()
        net.load_state_dict(load_state(wdir / "flownet.pkl"), strict=True)
        net = net.eval().to(self.device)
        self.net = net.half() if self.fp16 else net

    def _tensor(self, a: np.ndarray):
        torch = self.torch
        x = torch.from_numpy(np.array(a, copy=True)).to(self.device).permute(2, 0, 1)[None]
        x = x.half() if self.fp16 else x.float()
        return x / 255.0

    def interpolate(self, a: np.ndarray, b: np.ndarray, ts: list[float]) -> list[np.ndarray]:
        """Frames between RGB uint8 frames ``a`` (t=0) and ``b`` (t=1) at each time in ``ts`` (0 < t < 1)."""
        torch = self.torch
        if not ts:
            return []
        F = torch.nn.functional
        with torch.inference_mode():
            x0, x1 = self._tensor(a), self._tensor(b)
            h, w = x0.shape[2:]
            ph = (self.align - h % self.align) % self.align
            pw = (self.align - w % self.align) % self.align
            x0, x1 = F.pad(x0, (0, pw, 0, ph)), F.pad(x1, (0, pw, 0, ph))
            out = []
            for t in ts:
                step = torch.full((1, 1, 1, 1), float(t), device=self.device, dtype=x0.dtype)
                y = self.net(x0, x1, step, self.scale_list)[0, :, :h, :w]
                y = (y.float().clamp(0, 1) * 255 + 0.5).byte().permute(1, 2, 0).cpu().numpy()
                out.append(y)
            return out
