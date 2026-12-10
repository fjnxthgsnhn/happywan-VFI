"""ffmpeg/ffprobe helpers: probe, frame reader (decode order = presentation order, no frame-rate conversion), writer."""
import json
import shutil
import subprocess
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Iterator

import numpy as np


class ToolError(RuntimeError):
    pass


def require_ffmpeg() -> None:
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            raise ToolError(f"{tool} was not found on PATH")


@dataclass
class VideoInfo:
    path: str
    width: int
    height: int
    fps: Fraction
    frames: int
    duration: float
    has_audio: bool
    constant_rate: bool
    color: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"path": self.path, "width": self.width, "height": self.height, "fps": str(self.fps), "fps_float": float(self.fps),
                "frames": self.frames, "duration": self.duration, "has_audio": self.has_audio, "constant_rate": self.constant_rate}


def _ffprobe(args: list[str]) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", *args, "-of", "json"], capture_output=True, text=True)
    if out.returncode != 0:
        raise ToolError(out.stderr.strip() or "ffprobe failed")
    return json.loads(out.stdout)


def probe(path: str) -> VideoInfo:
    v = _ffprobe(["-select_streams", "v:0", "-count_packets", "-show_entries",
                  "stream=width,height,r_frame_rate,avg_frame_rate,nb_read_packets,color_space,color_transfer,color_primaries:format=duration",
                  path])
    if not v.get("streams"):
        raise ToolError(f"no video stream in {path}")
    s = v["streams"][0]
    a = _ffprobe(["-select_streams", "a", "-show_entries", "stream=index", path])
    r, avg = Fraction(s["r_frame_rate"]), Fraction(s.get("avg_frame_rate") or s["r_frame_rate"])
    color = {k: s[k] for k in ("color_space", "color_transfer", "color_primaries") if s.get(k) and s[k] != "unknown"}
    return VideoInfo(path=path, width=int(s["width"]), height=int(s["height"]), fps=r, frames=int(s["nb_read_packets"]),
                     duration=float(v["format"]["duration"]), has_audio=bool(a.get("streams")),
                     constant_rate=abs(float(r) - float(avg)) < 0.01 * float(r), color=color)


def read_frames(path: str, width: int, height: int, pix_fmt: str = "rgb24", scale: tuple[int, int] | None = None) -> Iterator[np.ndarray]:
    """Yield every decoded frame once, in presentation order, without dropping or duplicating."""
    vf = ["-vf", f"scale={scale[0]}:{scale[1]}:flags=area"] if scale else []
    w, h = scale or (width, height)
    ch = {"rgb24": 3, "gray": 1}[pix_fmt]
    size = w * h * ch
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-i", path, "-map", "0:v:0", "-fps_mode", "passthrough", *vf,
                             "-f", "rawvideo", "-pix_fmt", pix_fmt, "-"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    finished = False
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                finished = True
                break
            arr = np.frombuffer(buf, np.uint8)
            yield arr.reshape(h, w) if ch == 1 else arr.reshape(h, w, ch)
    finally:
        if not finished:  # the caller stopped early: stop ffmpeg instead of reporting its broken pipe
            proc.kill()
        proc.stdout.close()
        err = proc.stderr.read().decode(errors="replace")
        proc.stderr.close()
        if proc.wait() not in (0, None) and finished and err.strip():
            raise ToolError(err.strip())


class Writer:
    """Encode RGB frames at a fixed rate; audio is stream-copied from ``audio_from`` when it has audio."""

    def __init__(self, out: str, width: int, height: int, fps: Fraction, audio_from: str | None = None,
                 crf: int = 14, preset: str = "slow", color: dict | None = None):
        args = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
                "-framerate", f"{fps.numerator}/{fps.denominator}", "-i", "-"]
        if audio_from:
            args += ["-i", audio_from, "-map", "0:v", "-map", "1:a?", "-c:a", "copy"]
        args += ["-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p"]
        for key, flag in (("color_primaries", "-color_primaries"), ("color_transfer", "-color_trc"), ("color_space", "-colorspace")):
            if color and color.get(key):
                args += [flag, color[key]]
        args += ["-movflags", "+faststart", out]
        self.proc = subprocess.Popen(args, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        self.count = 0

    def write(self, frame: np.ndarray) -> None:
        self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        self.count += 1

    def close(self) -> None:
        self.proc.stdin.close()
        err = self.proc.stderr.read().decode(errors="replace")
        if self.proc.wait() != 0:
            raise ToolError(err.strip() or "ffmpeg encoding failed")
