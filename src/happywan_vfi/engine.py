"""GIMM-VFI inference without ComfyUI.

Loads the ``gimmvfi`` package from the pinned kijai/ComfyUI-GIMM-VFI checkout (fetched by setup, not
redistributed here) and the Kijai safetensors weights, the same way the ComfyUI loader node does.
GIMM-VFI code and weights are under the S-Lab License 1.0 (non-commercial use only).
"""
import hashlib
import sys
import warnings
from pathlib import Path

import numpy as np

from . import paths


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check_weights(model: str, weights_dir: Path, verify_hash: bool = True) -> list[str]:
    """Return a list of problems (empty when all weight files for ``model`` are present and match the pins)."""
    problems = []
    for name, meta in paths.weight_files(model).items():
        p = weights_dir / name
        if not p.is_file():
            problems.append(f"missing {p}")
        elif p.stat().st_size != meta["size"]:
            problems.append(f"size mismatch {p}")
        elif verify_hash and sha256(p) != meta["sha256"]:
            problems.append(f"sha256 mismatch {p}")
    return problems


class GimmVFI:
    def __init__(self, model: str = "r", device: str = "cuda:0", weights_dir: str | None = None,
                 source_dir: str | None = None, ds_factor: float = 1.0, verify_hash: bool = True):
        import torch
        import yaml
        from omegaconf import OmegaConf
        from safetensors.torch import load_file

        if model not in ("r", "f"):
            raise ValueError("model must be 'r' (RAFT flow) or 'f' (FlowFormer flow)")
        src = paths.gimm_source_dir(source_dir)
        if not (src / "gimmvfi").is_dir():
            raise FileNotFoundError(f"GIMM-VFI source not found at {src}; run setup first")
        wdir = paths.weights_dir(weights_dir)
        problems = check_weights(model, wdir, verify_hash)
        if problems:
            raise FileNotFoundError("GIMM-VFI weights not ready: " + "; ".join(problems))
        if not torch.cuda.is_available():
            raise RuntimeError("GIMM-VFI needs a CUDA GPU (its warping kernels run through cupy)")

        # upstream code uses deprecated torch APIs; keep the console readable
        warnings.filterwarnings("ignore", category=FutureWarning, message=r".*torch\.cuda\.amp\.autocast.*")
        warnings.filterwarnings("ignore", category=UserWarning, message=r".*torch\.meshgrid.*")
        if str(src) not in sys.path:
            sys.path.insert(0, str(src))
        from gimmvfi.generalizable_INR.configs import GIMMVFIConfig
        from gimmvfi.utils.utils import InputPadder, RaftArgs, easydict_to_dict

        self.torch, self.InputPadder = torch, InputPadder
        self.device = torch.device(device)
        torch.cuda.set_device(self.device)  # cupy kernels run on the current CUDA device
        self.ds_factor = ds_factor
        self.model_name = model

        cfg_path = src / "configs" / "gimmvfi" / ("gimmvfi_r_arb.yaml" if model == "r" else "gimmvfi_f_arb.yaml")
        with open(cfg_path, encoding="utf-8") as f:
            cfg = OmegaConf.create(easydict_to_dict(yaml.load(f, Loader=yaml.FullLoader)))
        cfg = OmegaConf.merge(GIMMVFIConfig.create(cfg.arch), cfg.arch)
        if model == "r":
            from gimmvfi.generalizable_INR.gimmvfi_r import GIMMVFI_R
            from gimmvfi.generalizable_INR.raft import RAFT
            net = GIMMVFI_R(torch.float32, cfg)
            flow = RAFT(RaftArgs(small=False, mixed_precision=False, alternate_corr=False))
            flow.load_state_dict(load_file(str(wdir / "raft-things_fp32.safetensors")), strict=True)
            main_w = "gimmvfi_r_arb_lpips_fp32.safetensors"
        else:
            from gimmvfi.generalizable_INR.gimmvfi_f import GIMMVFI_F
            from gimmvfi.generalizable_INR.flowformer.core.FlowFormer.LatentCostFormer.transformer import FlowFormer
            from gimmvfi.generalizable_INR.flowformer.configs.submission import get_cfg
            net = GIMMVFI_F(torch.float32, cfg)
            flow = FlowFormer(get_cfg().latentcostformer)
            flow.load_state_dict(load_file(str(wdir / "flowformer_sintel_fp32.safetensors")), strict=True)
            main_w = "gimmvfi_f_arb_lpips_fp32.safetensors"
        net.load_state_dict(load_file(str(wdir / main_w)), strict=False)  # strict=False as in the reference loader
        net.flow_estimator = flow.to(self.device)
        self.net = net.eval().to(self.device)

    def interpolate(self, a: np.ndarray, b: np.ndarray, ts: list[float]) -> list[np.ndarray]:
        """Frames between RGB uint8 frames ``a`` (t=0) and ``b`` (t=1) at each time in ``ts`` (0 < t < 1)."""
        torch = self.torch
        if not ts:
            return []
        with torch.no_grad():
            x0 = torch.from_numpy(np.array(a, copy=True)).permute(2, 0, 1)[None].float().div(255).to(self.device)
            x1 = torch.from_numpy(np.array(b, copy=True)).permute(2, 0, 1)[None].float().div(255).to(self.device)
            pad = self.InputPadder(x0.shape, 32)
            x0, x1 = pad.pad(x0, x1)
            xs = torch.cat((x0.unsqueeze(2), x1.unsqueeze(2)), dim=2)
            coords = [(self.net.sample_coord_input(1, xs.shape[-2:], [t], device=self.device, upsample_ratio=self.ds_factor), None) for t in ts]
            steps = [t * torch.ones(1, device=self.device) for t in ts]
            preds = self.net(xs, coords, t=steps, ds_factor=self.ds_factor)["imgt_pred"]
            out = []
            for p in preds:
                img = pad.unpad(p)[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
                out.append((img * 255 + 0.5).astype(np.uint8))
            return out
