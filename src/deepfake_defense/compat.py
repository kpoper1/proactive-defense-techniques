"""
Compatibility helpers that the Colab notebook handled inline:

* safe torch.load  (torch >= 2.6 defaults weights_only=True, which breaks the
  pickled SimSwap ArcFace module; also maps CUDA-saved checkpoints to CPU when
  no GPU is present). Idempotent, same idea as Section 13a.
* repo_context     (the five repos all use generic top-level module names:
  `models`, `model`, `core`, `nn`, `utils`, `util`, `options`, ... The notebook
  purged sys.modules by hand before each import; this does it in one place.)
* imread / imwrite that work with non-ASCII Windows paths (cv2.imread does not).
"""
from __future__ import annotations

import contextlib
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.serialization as _torch_ser

# ---------------------------------------------------------------------------
# torch.load patch
# ---------------------------------------------------------------------------
_REAL_TORCH_LOAD = _torch_ser.load   # pristine loader, never monkeypatched


def _make_safe_load(_real):
    def _safe_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        if not torch.cuda.is_available() and "map_location" not in kwargs and len(args) < 2:
            kwargs["map_location"] = "cpu"
        try:
            return _real(*args, **kwargs)
        except TypeError:   # very old torch without weights_only
            kwargs.pop("weights_only", None)
            return _real(*args, **kwargs)
    _safe_load._is_dfd_patch = True
    return _safe_load


def patch_torch_load() -> None:
    torch.load = _make_safe_load(_REAL_TORCH_LOAD)


patch_torch_load()

# ---------------------------------------------------------------------------
# Import a repo's modules without name clashes
# ---------------------------------------------------------------------------
# every generic top-level name used by any of the five repos
_CLASHING = ["models", "model", "options", "util", "utils", "core", "nn",
             "data", "helpers", "attgan", "switchable_norm", "solver",
             "data_loader", "logger", "insightface_func", "parsing_model"]


def _purge(names):
    for m in list(sys.modules):
        root = m.split(".")[0]
        if root in names:
            del sys.modules[m]


@contextlib.contextmanager
def repo_context(repo_dir, purge=_CLASHING):
    """Put `repo_dir` first on sys.path and drop cached modules from other repos.

    Objects you build inside the `with` block keep working after it exits
    (exactly like the notebook: BiSeNet keeps running after SimSwap's import).
    """
    repo_dir = str(Path(repo_dir).resolve())
    if not Path(repo_dir).is_dir():
        raise FileNotFoundError(
            f"{repo_dir} not found. Run  python scripts/setup_models.py  first.")
    _purge(purge)
    while repo_dir in sys.path:
        sys.path.remove(repo_dir)
    sys.path.insert(0, repo_dir)
    try:
        yield
    finally:
        while repo_dir in sys.path:
            sys.path.remove(repo_dir)


# ---------------------------------------------------------------------------
# Image I/O that survives Windows paths with Arabic / spaces / OneDrive names
# ---------------------------------------------------------------------------
def imread_bgr(path) -> np.ndarray | None:
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imread_rgb(path) -> np.ndarray | None:
    bgr = imread_bgr(path)
    return None if bgr is None else cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def imwrite_rgb(path, rgb_uint8, quality: int = 95) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower() or ".png"
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2BGR), params)
    if not ok:
        raise IOError(f"could not encode {path}")
    buf.tofile(str(path))


def list_images(folder, recursive: bool = False, exts=None):
    from .config import IMG_EXTS
    exts = exts or IMG_EXTS
    folder = Path(folder)
    it = folder.rglob("*") if recursive else folder.glob("*")
    return sorted(p for p in it if p.is_file() and p.suffix.lower() in exts)
