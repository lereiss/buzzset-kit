"""Collect environment metadata (versions, hardware) for run_info.json files."""

from __future__ import annotations

import platform
import sys
from importlib import metadata
from pathlib import Path

_PACKAGES = ("buzzset-kit", "rfdetr", "ultralytics", "sahi", "torch", "torchvision", "pycocotools", "numpy")
REPO_ROOT = Path(__file__).resolve().parents[3]


def portable_path(path: str | Path, root: str | Path = REPO_ROOT) -> str:
    """``path`` relative to ``root`` if it lies inside it, otherwise only its file name.

    Keeps machine-specific absolute paths (user names, mount points) out of run_info files.
    """
    path = Path(path).resolve()
    try:
        return path.relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return path.name


def _gpu() -> list[str]:
    try:
        import torch
        if torch.cuda.is_available():
            return [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception:
        pass
    return []


def collect_run_info(**extra) -> dict:
    versions = {}
    for pkg in _PACKAGES:
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = None
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "gpus": _gpu(),
        "packages": versions,
    }
    info.update(extra)
    return info
