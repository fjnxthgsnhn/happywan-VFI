# Third-party notices

happywan-VFI does not include any third-party code or model weights. Setup fetches them from their
own sources at pinned versions (see `setup/third_party.json`). Their licenses apply to your use of them.

| Component | Source | Pinned version | License |
| --- | --- | --- | --- |
| GIMM-VFI inference code (`gimmvfi` package, configs) | https://github.com/kijai/ComfyUI-GIMM-VFI (port of https://github.com/GSeanCDAT/GIMM-VFI) | commit `4c9a3123762af85e7c796e41737da0b70c75d72d` | S-Lab License 1.0 — **non-commercial use only** |
| GIMM-VFI weights (safetensors) | https://huggingface.co/Kijai/GIMM-VFI_safetensors | revision `c1089661cf9ac6dcc32fa375ff698f06b3412aff` | S-Lab License 1.0 — **non-commercial use only** |
| RAFT / FlowFormer (flow estimators inside GIMM-VFI) | bundled in the GIMM-VFI source above | — | see the licenses inside that checkout |
| PyTorch, CuPy and the Python packages in `setup/requirements.txt` | PyPI / download.pytorch.org | pinned in `setup/` | their own licenses |
| FFmpeg | install separately | — | LGPL/GPL depending on your build |

## What "non-commercial only" means for you

The S-Lab License 1.0 allows redistribution and use **for non-commercial purposes**. Frames produced by
GIMM-VFI come from those weights. If you plan to use the output commercially (for example monetized
videos, client work or advertising), read the license text in the GIMM-VFI repository and obtain
permission from its authors first. The `drop` mode of happywan-VFI does not use GIMM-VFI at all.
