"""Command line: analyze / fix / doctor / selftest."""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from . import __version__, paths
from .detect import classify, frame_diffs
from .video import ToolError, probe, require_ffmpeg


def log(msg: str, quiet: bool = False) -> None:
    if not quiet:
        print(msg, file=sys.stderr, flush=True)


def add_detect_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("repeat detection")
    g.add_argument("--ratio", type=float, default=0.1, help="repeat if its difference is below RATIO x the mean of its neighbours (default 0.1)")
    g.add_argument("--min-motion", type=float, default=0.3, help="ignore frames whose neighbours move less than this (default 0.3)")
    g.add_argument("--cut", type=float, default=40.0, help="difference treated as a scene cut (default 40)")
    g.add_argument("--cadence", type=int, default=4, help="cadence length for the phase check (default 4)")
    g.add_argument("--phase", default="auto", help="'auto' (keep only the dominant phase if it holds >= 80%% of candidates), 'none', or a fixed phase number")
    g.add_argument("--analysis-width", type=int, default=640, help="downscale width for the difference pass (default 640)")


def parse_phase(v: str):
    if v in ("auto", "none"):
        return v
    return int(v)


def detect(path: str, a, quiet: bool):
    info = probe(path)
    if not info.constant_rate:
        log("warning: input looks variable frame rate; results assume constant-rate frames", quiet)
    mad = frame_diffs(info, a.analysis_width, (lambda m: log(m, quiet)))
    det = classify(mad, float(info.fps), a.ratio, a.min_motion, a.cut, a.cadence, parse_phase(a.phase))
    return info, mad, det


def cmd_analyze(a) -> int:
    require_ffmpeg()
    info, mad, det = detect(a.input, a, a.json)
    if a.csv:
        rep = set(det.repeats)
        with open(a.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["frame", "mad", "repeat"])
            for i, m in enumerate(mad):
                w.writerow([i, "" if i == 0 else round(float(m), 4), int(i in rep)])
    res = {"tool": "happywan-vfi", "version": __version__, "input": info.as_dict(), "detection": det.summary()}
    if a.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        s = res["detection"]
        print(f"{a.input}: {info.frames} frames @ {float(info.fps):.3f} fps, {info.width}x{info.height}")
        print(f"repeats: {s['repeats']}  effective fps: {s['effective_fps']}")
        print(f"phase: {s['phase']} (cadence {s['cadence']}), candidates by phase: {s['phase_hist']}")
        print(f"intervals between repeats: {s['interval_hist']}")
        if s["off_phase_candidates_dropped"]:
            print(f"off-phase candidates ignored: {s['off_phase_candidates_dropped']}")
    return 0


def cmd_fix(a) -> int:
    require_ffmpeg()
    src, out = Path(a.input).resolve(), Path(a.output).resolve()
    if src == out:
        raise SystemExit("output must differ from input")
    if out.exists() and not a.overwrite:
        raise SystemExit(f"{out} exists (use --overwrite)")
    info, mad, det = detect(str(src), a, a.quiet)
    log(f"repeats: {len(det.repeats)} of {info.frames} frames (effective {det.effective_fps:.2f} fps), phase {det.phase}", a.quiet)
    engine = None
    if a.mode != "drop" and det.repeats or a.mode == "retime":
        from .engine import GimmVFI
        log(f"loading GIMM-VFI ({a.model}) on {a.device}", a.quiet)
        engine = GimmVFI(a.model, a.device, a.weights_dir, a.gimm_source, a.ds_factor)
    from .process import rebuild
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".partial" + out.suffix)
    stats = rebuild(info, str(tmp), det.repeats, mad, a.mode, a.fps, engine, a.cut, a.crf, a.preset, (lambda m: log(m, a.quiet)))
    os.replace(tmp, out)
    check = probe(str(out))
    report = {"tool": "happywan-vfi", "version": __version__, "input": info.as_dict(), "output": check.as_dict(),
              "detection": det.summary(), "rebuild": stats,
              "model": None if engine is None else {"name": f"GIMM-VFI-{a.model.upper()}", "ds_factor": a.ds_factor,
                                                    "source_commit": paths.pins()["gimm_vfi_source"]["commit"],
                                                    "weights_revision": paths.pins()["gimm_vfi_weights"]["revision"]}}
    rp = Path(a.report) if a.report else out.with_suffix(".report.json")
    rp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"wrote {out} ({stats['frames_out']} frames @ {stats['fps_out_float']} fps; interpolated {stats['interpolated']}, "
        f"nearest at cuts {stats['nearest_at_cut']}) and {rp}", a.quiet)
    if a.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def cmd_doctor(a) -> int:
    checks = []

    def add(name, ok, detail=""):
        checks.append({"check": name, "ok": bool(ok), "detail": detail})

    for t in ("ffmpeg", "ffprobe", "git"):
        add(t, shutil.which(t), shutil.which(t) or "not on PATH")
    try:
        import torch
        cuda = torch.cuda.is_available()
        add("torch", True, f"{torch.__version__} cuda={torch.version.cuda}")
        add("cuda device", cuda, ", ".join(f"{i}: {torch.cuda.get_device_name(i)}" for i in range(torch.cuda.device_count())) if cuda else "no CUDA device")
    except Exception as e:  # noqa: BLE001
        add("torch", False, repr(e))
    try:
        import cupy
        k = cupy.ElementwiseKernel("float32 x", "float32 y", "y = x * 2", "happywan_vfi_doctor")
        x = k(cupy.arange(4, dtype=cupy.float32)).sum().item()  # compiles a kernel: needs the CUDA 12.x toolkit
        add("cupy", x == 12, f"{cupy.__version__} (kernel compile ok, CUDA at {cupy.cuda.get_cuda_path()})")
    except Exception as e:  # noqa: BLE001
        add("cupy", False, repr(e))
    pins = paths.pins()
    src = paths.gimm_source_dir(a.gimm_source)
    head = ""
    if (src / ".git").exists():
        head = subprocess.run(["git", "-C", str(src), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    want = pins["gimm_vfi_source"]["commit"]
    add("GIMM-VFI source", (src / "gimmvfi").is_dir() and (head == want or not head), f"{src} @ {head or 'no git metadata'} (pinned {want[:12]})")
    from .engine import check_weights
    wdir = paths.weights_dir(a.weights_dir)
    for m in ("r", "f"):
        probs = check_weights(m, wdir, verify_hash=not a.fast)
        add(f"weights model {m}", not probs, str(wdir) if not probs else "; ".join(probs))
    ok_r = all(c["ok"] for c in checks if c["check"] != "weights model f")
    if a.json:
        print(json.dumps({"ok": ok_r, "checks": checks}, ensure_ascii=False, indent=2))
    else:
        for c in checks:
            print(f"[{'ok' if c['ok'] else '--'}] {c['check']}: {c['detail']}")
        print("ready (model r)" if ok_r else "not ready")
    return 0 if ok_r else 1


def cmd_selftest(a) -> int:
    """Synthetic end-to-end test: an 18 fps moving pattern turned into 24 fps by repeating one frame in four."""
    require_ffmpeg()
    work = Path(a.keep) if a.keep else Path(tempfile.mkdtemp(prefix="happywan-vfi-"))
    work.mkdir(parents=True, exist_ok=True)
    src = work / "synthetic_18in24.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=18:duration=4",
                    "-vf", "fps=24", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", str(src)], check=True)
    ns = argparse.Namespace(ratio=0.1, min_motion=0.3, cut=40.0, cadence=4, phase="auto", analysis_width=640)
    info, mad, det = detect(str(src), ns, False)
    ok_detect = abs(det.effective_fps - 18.0) < 0.6 and det.phase is not None
    log(f"input: {len(det.repeats)} repeats, effective {det.effective_fps:.2f} fps, phase {det.phase}")
    from .engine import GimmVFI
    from .process import rebuild
    engine = GimmVFI(a.model, a.device, a.weights_dir, a.gimm_source)
    out = work / "synthetic_fixed.mp4"
    stats = rebuild(info, str(out), det.repeats, mad, "replace", None, engine)
    _, _, det2 = detect(str(out), ns, False)
    ok_fix = stats["frames_out"] == info.frames and len(det2.repeats) == 0
    print(json.dumps({"ok": ok_detect and ok_fix, "input_repeats": len(det.repeats), "input_effective_fps": round(det.effective_fps, 3),
                      "output_frames": stats["frames_out"], "output_repeats": len(det2.repeats), "work_dir": str(work)}, indent=2))
    if not a.keep:
        shutil.rmtree(work, ignore_errors=True)
    return 0 if ok_detect and ok_fix else 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="happywan-vfi", description=__doc__)
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    pa = sub.add_parser("analyze", help="find repeated frames and report the cadence")
    pa.add_argument("input")
    pa.add_argument("--csv", help="write per-frame differences and repeat flags")
    pa.add_argument("--json", action="store_true", help="print the full result as JSON")
    add_detect_args(pa)
    pa.set_defaults(func=cmd_analyze)

    pf = sub.add_parser("fix", help="remove repeats and rebuild with GIMM-VFI")
    pf.add_argument("input")
    pf.add_argument("output")
    pf.add_argument("--mode", choices=("replace", "drop", "retime"), default="replace",
                    help="replace: interpolate only the repeat slots (default); drop: keep unique frames only; retime: uniform --fps grid")
    pf.add_argument("--fps", type=float, help="output frame rate for --mode retime")
    pf.add_argument("--model", choices=("r", "f"), default="r", help="GIMM-VFI-R (RAFT flow, default) or GIMM-VFI-F (FlowFormer flow)")
    pf.add_argument("--device", default="cuda:0", help="torch CUDA device (default cuda:0)")
    pf.add_argument("--ds-factor", type=float, default=1.0, help="GIMM-VFI internal downscale; lower it (e.g. 0.5) for large frames")
    pf.add_argument("--crf", type=int, default=14)
    pf.add_argument("--preset", default="slow")
    pf.add_argument("--report", help="report JSON path (default: <output>.report.json)")
    pf.add_argument("--overwrite", action="store_true")
    pf.add_argument("--json", action="store_true", help="also print the report to stdout")
    pf.add_argument("--quiet", action="store_true")
    add_detect_args(pf)
    pf.set_defaults(func=cmd_fix)

    pd = sub.add_parser("doctor", help="check ffmpeg, CUDA, cupy, GIMM-VFI source and weights")
    pd.add_argument("--json", action="store_true")
    pd.add_argument("--fast", action="store_true", help="skip sha256 of weight files")
    pd.set_defaults(func=cmd_doctor)

    ps = sub.add_parser("selftest", help="synthetic end-to-end test on the GPU")
    ps.add_argument("--model", choices=("r", "f"), default="r")
    ps.add_argument("--device", default="cuda:0")
    ps.add_argument("--keep", help="keep test files in this folder")
    ps.set_defaults(func=cmd_selftest)

    for q in (pf, pd, ps):
        q.add_argument("--weights-dir", help="folder with the GIMM-VFI .safetensors files (else HAPPYWAN_VFI_WEIGHTS, .local/config.json, ./weights)")
        q.add_argument("--gimm-source", help="pinned kijai/ComfyUI-GIMM-VFI checkout (else HAPPYWAN_VFI_GIMM_SRC, .local/config.json, ./third_party)")

    a = p.parse_args(argv)
    try:
        return a.func(a)
    except (ToolError, FileNotFoundError, RuntimeError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
