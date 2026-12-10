"""Repository paths, pins and local settings.

The package is installed in editable mode from the repository, so the repository root is two levels
above this package. Local settings live in ``.local/config.json`` (git-ignored) and are written by setup.
"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PINS_FILE = ROOT / "setup" / "third_party.json"
CONFIG_FILE = ROOT / ".local" / "config.json"


def pins() -> dict:
    return json.loads(PINS_FILE.read_text(encoding="utf-8"))


def config() -> dict:
    try:
        return json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


def gimm_source_dir(override: str | None = None) -> Path:
    """Folder that contains the ``gimmvfi`` package and ``configs/`` from the pinned GIMM-VFI checkout."""
    for p in (override, os.environ.get("HAPPYWAN_VFI_GIMM_SRC"), config().get("gimm_source_dir")):
        if p:
            return Path(p)
    return ROOT / pins()["gimm_vfi_source"]["path"]


def weights_dir(override: str | None = None) -> Path:
    for p in (override, os.environ.get("HAPPYWAN_VFI_WEIGHTS"), config().get("weights_dir")):
        if p:
            return Path(p)
    return ROOT / "weights"


def weight_files(model: str) -> dict:
    files = pins()["gimm_vfi_weights"]["files"]
    return {name: meta for name, meta in files.items() if model in meta["models"]}
