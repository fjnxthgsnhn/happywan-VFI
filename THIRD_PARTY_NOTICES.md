# Third-party notices

| Component | Source | Pinned version | License | How it is used |
| --- | --- | --- | --- | --- |
| RIFE v4.25 network code (`src/happywan_vfi/rife/`) | https://github.com/hzwer/Practical-RIFE | commit `bbfd2ea90910789a860ea3e2b32a240cd577b75e` (model/warplayer.py, v4.25 train_log/IFNet_HDv3.py) | MIT, Copyright (c) 2021 hzwer | vendored and trimmed to inference; license in `src/happywan_vfi/rife/LICENSE-RIFE` |
| RIFE v4.25 weights (`flownet.pkl`) | Practical-RIFE README v4.25 download; setup fetches the byte-identical copy at https://huggingface.co/Isi99999/Frame_Interpolation_Models (`4.25/train_log/flownet.pkl`) | mirror revision `bfbc870b7155e71d1ec2255f8dd800d065650e3d`, sha256 `6615790efd627772917205db291f51cd392528a157ecbb2ecaeec3bff8eb6de2` | MIT (the Practical-RIFE README states the downloads are under the same MIT license) | downloaded by setup only on request, not stored in this repository |
| PyTorch, torchvision, NumPy | PyPI / download.pytorch.org | pinned in `setup/` | their own licenses (BSD-style) | installed by setup |
| FFmpeg | install separately | — | LGPL/GPL depending on your build | called as an external program |

The mirror file was checked against the official Google Drive release of v4.25 (file id
`1ZKjcbmt1hypiFprJPIKW0Tt0lr_2i7bg`): `flownet.pkl`, `IFNet_HDv3.py`, `RIFE_HDv3.py` and `refine.py` are
byte-identical.

RIFE paper: Huang, Zhang, Heng, Shi, Zhou. *Real-Time Intermediate Flow Estimation for Video Frame
Interpolation*, ECCV 2022.
