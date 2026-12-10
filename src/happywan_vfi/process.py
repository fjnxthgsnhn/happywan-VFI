"""Rebuild a video from its unique frames.

All modes first drop the detected repeats; the remaining frames ("anchors") keep their original time
positions (frame index in the source). Then:

- ``replace``: output every original time slot at the source rate. Anchors pass through unchanged and each
  repeat slot is interpolated between its surrounding anchors (t = 0.5 for a single repeat). Frame count,
  duration and audio sync are unchanged.
- ``drop``: output only the anchors, at ``fps * anchors / frames`` so the duration stays the same
  (18 fps for a perfect 3-in-4 cadence). No interpolation.
- ``retime``: output a uniform grid at ``--fps`` (e.g. 24, 30, 48, 60); every grid time that does not land on
  an anchor is interpolated between the two anchors around it.

Across a scene cut (any frame difference >= ``cut`` between two anchors) no interpolation is done; the
nearest anchor is used instead.
"""
import math
import time
from fractions import Fraction

import numpy as np

from .video import VideoInfo, Writer, read_frames

EPS = 1e-6


def output_rate(info: VideoInfo, mode: str, anchors: int, fps: float | None) -> Fraction:
    if mode == "replace":
        return info.fps
    if mode == "drop":
        return (info.fps * anchors / info.frames).limit_denominator(1001)
    if not fps or fps <= 0:
        raise ValueError("retime needs --fps")
    return Fraction(fps).limit_denominator(1001)


def target_times(info: VideoInfo, mode: str, out_fps: Fraction) -> list[float]:
    """Output frame times in source-frame units (frame i of the source sits at time i)."""
    if mode == "replace":
        return [float(i) for i in range(info.frames)]
    count = math.floor(info.frames * out_fps / info.fps + EPS)
    step = float(info.fps / out_fps)
    return [k * step for k in range(count)]


def rebuild(info: VideoInfo, out: str, repeats: list[int], mad: np.ndarray, mode: str, fps: float | None,
            engine=None, cut: float = 40.0, crf: int = 14, preset: str = "slow", progress=None) -> dict:
    rep = set(repeats)
    n_anchor = info.frames - len(rep)
    out_fps = output_rate(info, mode, n_anchor, fps)
    writer = Writer(out, info.width, info.height, out_fps, info.path if info.has_audio else None, crf, preset, info.color)
    stats = {"interpolated": 0, "passed_through": 0, "nearest_at_cut": 0}
    t0 = time.time()
    frames = ((i, f) for i, f in enumerate(read_frames(info.path, info.width, info.height)) if i not in rep)

    if mode == "drop":
        for i, f in frames:
            writer.write(f)
            stats["passed_through"] += 1
            if progress and writer.count % 240 == 0:
                progress(f"write {writer.count}/{n_anchor}")
    else:
        times = target_times(info, mode, out_fps)
        k = 0
        last_report = 0
        ia, fa = next(frames)
        for ib, fb in frames:
            seg = []
            while k < len(times) and times[k] < ib - EPS:
                seg.append(times[k])
                k += 1
            crosses_cut = any(mad[j] >= cut for j in range(ia + 1, ib + 1) if j < len(mad))
            ss = [(t - ia) / (ib - ia) for t in seg]
            need = [s for s in ss if s > EPS]
            made = {}
            if need and not crosses_cut:
                if engine is None:
                    raise ValueError(f"{mode} needs the interpolation engine")
                made = dict(zip(need, engine.interpolate(fa, fb, need)))
            for s in ss:
                if s <= EPS:
                    writer.write(fa)
                    stats["passed_through"] += 1
                elif crosses_cut:
                    writer.write(fa if s < 0.5 else fb)
                    stats["nearest_at_cut"] += 1
                else:
                    writer.write(made[s])
                    stats["interpolated"] += 1
            ia, fa = ib, fb
            if progress and writer.count // 240 != last_report:
                last_report = writer.count // 240
                progress(f"write {writer.count}/{len(times)}")
        while k < len(times):  # tail after the last anchor
            writer.write(fa)
            stats["passed_through"] += 1
            k += 1
    writer.close()
    return {"mode": mode, "fps_in": str(info.fps), "fps_out": str(out_fps), "fps_out_float": round(float(out_fps), 4),
            "frames_in": info.frames, "frames_out": writer.count, "repeats_removed": len(rep), **stats,
            "seconds": round(time.time() - t0, 1)}
