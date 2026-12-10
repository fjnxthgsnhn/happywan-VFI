#!/usr/bin/env bash
# Set up happywan-VFI on Linux: venv, pinned packages and (optionally) the RIFE 4.25 weights (MIT).
# Weights are NOT downloaded unless --download-weights is given.
#
#   setup/setup.sh                                   # environment only
#   setup/setup.sh --download-weights                # also download RIFE 4.25 flownet.pkl (~24 MB)
#   setup/setup.sh --weights-from /models/rife4.25   # folder that holds flownet.pkl
#   options: --python 3.12  --torch-index URL  --skip-torch
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PINS="$ROOT/setup/third_party.json"
WEIGHTS_FROM=""; DOWNLOAD=0; SKIP_TORCH=0; PY=""; TORCH_INDEX=""
while [ $# -gt 0 ]; do
  case "$1" in
    --weights-from) WEIGHTS_FROM="$2"; shift 2;;
    --download-weights) DOWNLOAD=1; shift;;
    --skip-torch) SKIP_TORCH=1; shift;;
    --python) PY="$2"; shift 2;;
    --torch-index) TORCH_INDEX="$2"; shift 2;;
    *) echo "unknown option $1" >&2; exit 2;;
  esac
done
for t in ffmpeg ffprobe python3; do command -v "$t" >/dev/null || { echo "$t not found on PATH" >&2; exit 1; }; done
pin() { python3 -c "import json,sys;d=json.load(open('$PINS'));print(eval('d'+sys.argv[1]))" "$1"; }
PY="${PY:-$(pin "['python']")}"
TORCH_INDEX="${TORCH_INDEX:-$(pin "['torch']['index_url']")}"
VENV="$ROOT/.venv"; VPY="$VENV/bin/python"
echo "==> Python $PY venv"
if [ ! -x "$VPY" ]; then
  if command -v uv >/dev/null; then uv venv "$VENV" --python "$PY"; else "python$PY" -m venv "$VENV"; fi
fi
inst() { if command -v uv >/dev/null; then uv pip install --python "$VPY" "$@"; else "$VPY" -m pip install "$@"; fi; }
[ "$SKIP_TORCH" = 1 ] || inst --index-url "$TORCH_INDEX" "torch==$(pin "['torch']['version']")" "torchvision==$(pin "['torch']['torchvision']")"
inst -r "$ROOT/setup/requirements.txt"
inst --no-deps -e "$ROOT"

"$VPY" - "$WEIGHTS_FROM" "$DOWNLOAD" <<'PYEOF'
import hashlib, json, os, sys, urllib.request
from happywan_vfi import paths
src, download = sys.argv[1], sys.argv[2] == "1"
w = paths.pins()["rife_weights"]
want = w["files"]
def ok(p, m):
    if not os.path.isfile(p) or os.path.getsize(p) != m["size"]:
        return False
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest() == m["sha256"]
cfg = paths.config()
if src:
    d = os.path.abspath(src)
    bad = [n for n, m in want.items() if not ok(os.path.join(d, n), m)]
    if bad:
        sys.exit(f"missing or mismatched weights in {d}: {bad}")
    cfg["weights_dir"] = d
elif download:
    d = str(paths.ROOT / "weights" / f"rife{w['model']}"); os.makedirs(d, exist_ok=True)
    for n, m in want.items():
        dest = os.path.join(d, n)
        if ok(dest, m):
            continue
        url = f"https://huggingface.co/{w['mirror_repo']}/resolve/{w['mirror_revision']}/{w['mirror_path']}"
        print(f"==> downloading RIFE {w['model']} {n} (MIT)")
        urllib.request.urlretrieve(url, dest + ".part")
        if not ok(dest + ".part", m):
            os.remove(dest + ".part"); sys.exit(f"sha256 mismatch for {n}")
        os.replace(dest + ".part", dest)
    cfg.pop("weights_dir", None)
else:
    print("Weights were not installed. Re-run with --download-weights or --weights-from <folder>.")
paths.CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
paths.CONFIG_FILE.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
PYEOF
"$VPY" -m happywan_vfi doctor --fast || true
echo "Done. Run: .venv/bin/happywan-vfi analyze <video.mp4>"
