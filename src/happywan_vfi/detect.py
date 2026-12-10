"""Repeat-frame detection.

A frame ``i`` is a repeat when it is (almost) the same picture as frame ``i-1`` while the frames around it
move: ``mad[i] < ratio * mean(mad[i-1], mad[i+1])``, where ``mad[i]`` is the mean absolute luma difference
between frame ``i`` and ``i-1``. Lossy re-encoding means repeats are almost never bit-identical, so an
absolute threshold alone does not work; the ratio to the neighbours does.

HappyWan outputs place the repeats on one fixed phase of a 4-frame cadence (frame % 4 == 2 in the files we
checked). With ``phase="auto"`` the dominant phase is found and candidates off that phase are dropped, which
removes false hits on near-static shots.
"""
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from .video import VideoInfo, read_frames


def frame_diffs(info: VideoInfo, max_width: int = 640, progress=None) -> np.ndarray:
    """mad[i] = mean |Y_i - Y_{i-1}| on a downscaled luma plane (0-255). mad[0] is NaN."""
    scale = None
    if info.width > max_width:
        h = round(info.height * max_width / info.width / 2) * 2
        scale = (max_width, h)
    mads = [float("nan")]
    prev = None
    for i, y in enumerate(read_frames(info.path, info.width, info.height, "gray", scale)):
        y = y.astype(np.int16)
        if prev is not None:
            mads.append(float(np.abs(y - prev).mean()))
        prev = y
        if progress and i % 240 == 0:
            progress(f"analyse {i}/{info.frames}")
    return np.asarray(mads, dtype=np.float64)


@dataclass
class Detection:
    frames: int
    fps: float
    repeats: list[int]
    candidates: list[int]
    phase: int | None
    cadence: int
    phase_hist: dict
    cut_frames: list[int]
    params: dict = field(default_factory=dict)

    @property
    def effective_fps(self) -> float:
        return self.fps * (self.frames - len(self.repeats)) / self.frames if self.frames else 0.0

    def interval_hist(self) -> dict:
        c = Counter(b - a for a, b in zip(self.repeats, self.repeats[1:]))
        return {str(k): v for k, v in sorted(c.items())}

    def summary(self) -> dict:
        slots = sum(1 for i in range(1, self.frames) if self.phase is not None and i % self.cadence == self.phase)
        return {
            "frames": self.frames, "fps": self.fps, "repeats": len(self.repeats),
            "effective_fps": round(self.effective_fps, 3),
            "cadence": self.cadence, "phase": self.phase,
            "phase_slots": slots if self.phase is not None else None,
            "phase_share_of_candidates": self.params.get("phase_share"),
            "phase_hist": self.phase_hist, "interval_hist": self.interval_hist(),
            "off_phase_candidates_dropped": len(self.candidates) - len(self.repeats) if self.phase is not None else 0,
            "cut_frames": self.cut_frames, "params": {k: v for k, v in self.params.items() if k != "phase_share"},
            "repeat_frames": self.repeats,
        }


def classify(mad: np.ndarray, fps: float, ratio: float = 0.1, min_motion: float = 0.3, cut: float = 40.0,
             cadence: int = 4, phase: str | int = "auto", min_phase_share: float = 0.8) -> Detection:
    n = len(mad)
    cuts = [i for i in range(1, n) if mad[i] >= cut]
    cand = []
    for i in range(2, n - 1):
        a, b = mad[i - 1], mad[i + 1]
        nb = (a + b) / 2
        if nb >= min_motion and a < cut and b < cut and mad[i] < ratio * nb:
            cand.append(i)
    hist = Counter(i % cadence for i in cand)
    phase_hist = {str(k): hist.get(k, 0) for k in range(cadence)}
    chosen, share = None, None
    if phase == "auto" and cand:
        top, cnt = hist.most_common(1)[0]
        share = cnt / len(cand)
        if share >= min_phase_share:
            chosen = top
    elif isinstance(phase, int):
        chosen = phase % cadence
    repeats = [i for i in cand if chosen is None or i % cadence == chosen]
    params = {"ratio": ratio, "min_motion": min_motion, "cut": cut, "cadence": cadence, "phase_mode": str(phase),
              "min_phase_share": min_phase_share, "phase_share": None if share is None else round(share, 4)}
    return Detection(frames=n, fps=fps, repeats=repeats, candidates=cand, phase=chosen, cadence=cadence,
                     phase_hist=phase_hist, cut_frames=cuts, params=params)
