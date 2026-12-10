# happywan-VFI

Find the repeated frames in **Renoise HappyWan** videos and rebuild them with **GIMM-VFI** frame
interpolation, in plain Python (no ComfyUI).

HappyWan returns 24 fps files, but in the 45 s outputs we measured, one frame in every four is an almost
exact copy of the frame before it (frame `i % 4 == 2`, the same phase for the whole clip). The real picture
rate is about 18–19 fps, and the motion stutters every fourth frame. happywan-VFI

1. **analyzes** a video frame by frame and reports which frames are repeats and whether they follow a cadence,
2. **removes** the repeats, and
3. **rebuilds** the missing motion with GIMM-VFI (or simply drops the repeats).

> Not every HappyWan file has repeats. Three of four short 3 s clips we checked were true 24 fps.
> Always run `analyze` first.

日本語の概要: HappyWan の 24fps 出力には「4コマに1回、前のコマのコピー」が入っていることがあり、
実質 18〜19fps になります。このツールは重複コマを検出して取り除き、GIMM-VFI で補間し直します。
GIMM-VFI のコードと重みは **非商用ライセンス（S-Lab License 1.0）** です。

---

## Requirements

- Windows 10/11 or Linux, NVIDIA GPU with a recent driver (the pinned torch build uses CUDA 13.0; pass
  another `-TorchIndex` for older drivers)
- NVIDIA CUDA Toolkit 12.x (CuPy compiles GIMM-VFI's warping kernels with it; found through `CUDA_PATH`)
- `git`, `ffmpeg` and `ffprobe` on PATH (ffmpeg 5.1 or newer)
- [uv](https://docs.astral.sh/uv/) (recommended) or Python 3.10–3.12

## Setup

```powershell
# Windows
pwsh -NoProfile -File setup/setup.ps1                     # venv, packages, pinned GIMM-VFI source (no weights)
pwsh -NoProfile -File setup/setup.ps1 -DownloadWeights    # + download model R weights (~100 MB)
pwsh -NoProfile -File setup/setup.ps1 -WeightsFrom D:\models\gimm-vfi -Model all   # reuse weights you already have
```

```bash
# Linux
setup/setup.sh --download-weights            # or --weights-from /path/to/gimm-vfi
```

Setup creates `.venv/`, installs the pinned packages, clones the GIMM-VFI source into `third_party/` at a
pinned commit, and checks every weight file against a pinned sha256. Weights are only downloaded with
`-DownloadWeights` / `--download-weights`. Local settings go to `.local/config.json` (git-ignored).
Re-running setup is safe.

Check the installation:

```powershell
.venv\Scripts\happywan-vfi doctor        # tools, CUDA, cupy, source commit, weights
.venv\Scripts\happywan-vfi selftest      # synthetic 18-in-24 fps clip, end to end on the GPU
```

## Usage

```powershell
# 1. Look first
happywan-vfi analyze input.mp4
happywan-vfi analyze input.mp4 --json --csv input.diff.csv

# 2. Fix
happywan-vfi fix input.mp4 output.mp4                       # replace (default)
happywan-vfi fix input.mp4 output.mp4 --mode drop           # no interpolation
happywan-vfi fix input.mp4 output.mp4 --mode retime --fps 48
```

### Modes

| Mode | Output | Uses GIMM-VFI |
| --- | --- | --- |
| `replace` (default) | Same frame count, rate and duration. Unique frames pass through unchanged; only the repeat slots are rebuilt (t = 0.5 between the frames around them). Audio stays in sync. | yes |
| `drop` | Unique frames only, at `fps × unique / total` (18 fps for a perfect 3-in-4 cadence) so the duration is unchanged. | no |
| `retime` | A uniform grid at `--fps`, interpolated from the unique frames at their original times. | yes |

Audio is stream-copied. Across a scene cut nothing is interpolated; the nearest unique frame is used.
`fix` writes `<output>.report.json` with the detection, the rebuild counts and the pinned model versions.

### Detection

`mad[i]` is the mean absolute luma difference between frame `i` and `i-1` (0–255, on a copy at most 640 px
wide). Frame `i` is a repeat when `mad[i] < ratio × mean(mad[i-1], mad[i+1])` (default ratio 0.1), its
neighbours move at least `--min-motion` (0.3), and neither neighbour is a cut (`--cut`, 40). Re-encoded
repeats are almost never bit-identical, so the ratio, not an absolute threshold, decides.

With `--phase auto` (default) the dominant phase of the `--cadence` (4) is found; when it holds at least
80 % of the candidates, only that phase is kept, which removes false hits on near-static shots. Use
`--phase none` for footage without a cadence, or a number to force a phase.

### Options worth knowing

- `--device cuda:1` picks the GPU (torch numbering).
- `--model f` uses GIMM-VFI-F (FlowFormer flow) instead of GIMM-VFI-R (RAFT flow); needs `-Model f` or `all` weights.
- `--ds-factor 0.5` lowers GIMM-VFI's internal resolution for large frames or low VRAM.
- `--crf` / `--preset` control the libx264 output (default 14 / slow).
- `--weights-dir`, `--gimm-source` (or `HAPPYWAN_VFI_WEIGHTS`, `HAPPYWAN_VFI_GIMM_SRC`) override the paths.

## Limits

- The rebuilt frames are an interpolation, not the frames the model would have rendered. Check hands,
  fur, thin objects and fast motion.
- In the files we measured, the frame before each repeat moves about 1.6× more than the others. `replace`
  removes the freeze, but that uneven spacing remains; `retime` can even it out at the cost of rebuilding
  more frames.
- Input is assumed to be constant frame rate. `analyze` warns when it is not.

## License

The code in this repository is MIT (see `LICENSE`). **GIMM-VFI code and weights are not included and are
licensed under the S-Lab License 1.0 — non-commercial use only.** Output frames made by `replace` and
`retime` come from those weights. See `THIRD_PARTY_NOTICES.md` before any commercial use.

---

## Instructions for AI agents

Follow these rules when you operate this tool for a user.

1. **Setup.** Run `setup/setup.ps1` (Windows) or `setup/setup.sh` (Linux) from the repository root. Do not
   pip-install packages by hand or change the pins in `setup/` unless the user asks.
2. **Weights need the user's consent.** Never pass `-DownloadWeights` / `--download-weights` on your own.
   Ask the user first and tell them the weights are S-Lab License 1.0 (non-commercial only). If the user
   already has the files, use `-WeightsFrom <folder>` (setup verifies sha256).
3. **Check before work.** Run `happywan-vfi doctor --json` and read `ok`. If it is false, report the failing
   check; do not work around it.
4. **Analyze first.** Run `happywan-vfi analyze <input> --json`. Report `detection.repeats`,
   `detection.effective_fps`, `detection.phase` and `detection.interval_hist` to the user. If `repeats` is 0,
   say so and do not run `fix`.
5. **Ask about commercial use** before `replace` or `retime` if the purpose is unclear (monetized, client or
   advertising work). `drop` does not use GIMM-VFI.
6. **Never overwrite the input.** Write to a new file; pass `--overwrite` only for a file you created.
7. **Verify the result.** Run `analyze` on the output and confirm `detection.repeats` is 0 (for `replace`)
   and that the frame count and duration match `<output>.report.json`. Look at a few rebuilt frames
   (listed in `detection.repeat_frames` of the report) for artifacts before calling the work done.
8. **Report honestly.** Give the mode, the counts from the report (`interpolated`, `nearest_at_cut`), and
   any frames you did not inspect. Do not describe interpolated frames as original footage.
9. **Do not edit `third_party/`** (pinned upstream code) or commit `weights/`, `.local/`, `.venv/` or media.
10. Exit code 0 means success; on failure the CLI prints `error: ...` to stderr and exits 1.
