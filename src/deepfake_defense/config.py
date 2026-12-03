"""
Central configuration: every path the pipeline uses lives here.

Replaces the Colab-specific bits of the original notebook:
  /content/...                      -> PROJECT_ROOT/external/...  (repos + weights)
  /content/drive/MyDrive/...        -> your Google Drive for Desktop folder (auto-detected)
  /content/<uploaded image>.jpg     -> PRIMARY_IMAGE (searched in data/ and Drive)

You can override anything WITHOUT editing this file by setting environment
variables (or a .env file in the project root, see .env.example):
  DRIVE_ROOT      e.g.  G:\\My Drive
  IMG_DIR         e.g.  G:\\My Drive\\First 5k pics
  PRIMARY_IMAGE   full path to the single test image used in Sections 9-16
  BATCH_IMG_DIR   folder used by the Section 12 batch run
  DEVICE          cuda / cpu
"""
from __future__ import annotations

import os
import string
from pathlib import Path

import torch

# ---------------------------------------------------------------------------
# Project layout
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXTERNAL_DIR = PROJECT_ROOT / "external"     # cloned repos + their weights
DATA_DIR = PROJECT_ROOT / "data"             # optional local copies of images
OUTPUT_DIR = PROJECT_ROOT / "outputs"        # figures, CSVs, protected images

for _d in (EXTERNAL_DIR, DATA_DIR, OUTPUT_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def _load_dotenv(path: Path) -> None:
    """Tiny .env reader (KEY=VALUE per line) so no extra dependency is needed."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv(PROJECT_ROOT / ".env")

# ---------------------------------------------------------------------------
# Repos (same upstream repos as the notebook, pinned to a fixed commit so the
# thesis results are reproducible)
# ---------------------------------------------------------------------------
REPOS = {
    "face-parsing":   ("yakhyo/face-parsing",        "8a4729d95118d0e97c44185f9bdef3d6bfeaaf99"),
    "stargan":        ("yunjey/stargan",             "94dd002e93a2863d9b987a937b85925b80f7a19f"),
    "SimSwap":        ("neuralchen/SimSwap",         "bd7b7686a17f41dd11cfcd5d82f7e4c5eb94b780"),
    "AttGAN-PyTorch": ("elvisyjlin/AttGAN-PyTorch",  "be2d6c68049eeae4082365738b807aa49d214e77"),
    "stargan-v2":     ("clovaai/stargan-v2",         "875b70a150609e8a678ed8482562e7074cdce7e5"),
}

FACE_PARSING_DIR = EXTERNAL_DIR / "face-parsing"
STARGAN_DIR = EXTERNAL_DIR / "stargan"
SIMSWAP_DIR = EXTERNAL_DIR / "SimSwap"
ATTGAN_DIR = EXTERNAL_DIR / "AttGAN-PyTorch"
SGV2_DIR = EXTERNAL_DIR / "stargan-v2"

# ---------------------------------------------------------------------------
# Weights (same locations the notebook used, relative to each repo)
# ---------------------------------------------------------------------------
BISENET_BACKBONE = "resnet34"     # or "resnet18"
BISENET_N_CLASSES = 19
BISENET_WEIGHTS = FACE_PARSING_DIR / "weights" / f"{BISENET_BACKBONE}.pt"

STARGAN_CKPT = STARGAN_DIR / "stargan_celeba_128" / "models" / "200000-G.ckpt"

SIMSWAP_ARC = SIMSWAP_DIR / "arcface_model" / "arcface_checkpoint.tar"
SIMSWAP_GEN = SIMSWAP_DIR / "checkpoints" / "people" / "latest_net_G.pth"

ATTGAN_OUT_DIR = ATTGAN_DIR / "output"
ATTGAN_DRIVE_FOLDER = os.environ.get(
    "ATTGAN_DRIVE_FOLDER",
    "https://drive.google.com/drive/folders/15WPsuPJDCzhp2SvYZLRj8mAlT3zmoAMW",
)
ATTGAN_MODEL_DIR = os.environ.get("ATTGAN_MODEL_DIR", "").strip() or None

SGV2_CKPT = SGV2_DIR / "expr" / "checkpoints" / "celeba_hq" / "100000_nets_ema.ckpt"
SGV2_WING = SGV2_DIR / "expr" / "checkpoints" / "wing.ckpt"
SGV2_LM = SGV2_DIR / "expr" / "checkpoints" / "celeba_lm_mean.npz"

# Section 26: InSwapper (black-box swapper) + ArcFace R100 for the in-loop identity ensemble
INSW_DIR = EXTERNAL_DIR / "insightface"
INSW_SWAPPER = INSW_DIR / "inswapper_128.onnx"
INSW_DET = INSW_DIR / "det_10g.onnx"          # SCRFD, from buffalo_l
INSW_REC = INSW_DIR / "w600k_r50.onnx"        # InSwapper's own encoder, from buffalo_l (held out)
GLINT_R100 = INSW_DIR / "glintr100.onnx"      # ArcFace R100 Glint360K, from antelopev2 (in the loop)

# ---------------------------------------------------------------------------
# Google Drive (Google Drive for Desktop mounts My Drive as a normal folder)
# ---------------------------------------------------------------------------
def find_drive_root() -> Path | None:
    """Locate 'My Drive' from Google Drive for Desktop.

    Order: DRIVE_ROOT env var -> any drive letter with a 'My Drive' folder
    (Windows default is G:) -> ~/Google Drive/My Drive (mac / older clients).
    """
    env = os.environ.get("DRIVE_ROOT", "").strip()
    if env and Path(env).is_dir():
        return Path(env)
    candidates = []
    if os.name == "nt":
        for letter in string.ascii_uppercase:
            candidates += [Path(f"{letter}:/My Drive"), Path(f"{letter}:/Il mio Drive")]
    home = Path.home()
    candidates += [
        home / "Google Drive" / "My Drive",
        home / "GoogleDrive" / "My Drive",
        home / "My Drive",
        Path("/Volumes/GoogleDrive/My Drive"),
    ]
    candidates += list((home / "Library" / "CloudStorage").glob("GoogleDrive-*/My Drive")) \
        if (home / "Library" / "CloudStorage").is_dir() else []
    for c in candidates:
        try:
            if c.is_dir():
                return c
        except OSError:
            continue
    return None


DRIVE_ROOT = find_drive_root()

# Section 2: dataset folder ("/content/drive/MyDrive/First 5k pics" in Colab)
DRIVE_IMG_FOLDER_NAME = "First 5k pics"
IMG_DIR = Path(
    os.environ.get("IMG_DIR")
    or (DRIVE_ROOT / DRIVE_IMG_FOLDER_NAME if DRIVE_ROOT else DATA_DIR / DRIVE_IMG_FOLDER_NAME)
)

# Section 9: the single test image (was uploaded to /content in Colab)
PRIMARY_IMAGE_NAME = os.environ.get("PRIMARY_IMAGE_NAME", "000001.jpg")   # a CelebA image


def find_primary_image() -> Path:
    env = os.environ.get("PRIMARY_IMAGE", "").strip()
    if env:
        return Path(env)
    for c in [DATA_DIR / PRIMARY_IMAGE_NAME,
              *( [DRIVE_ROOT / PRIMARY_IMAGE_NAME] if DRIVE_ROOT else [] ),
              IMG_DIR / PRIMARY_IMAGE_NAME]:
        if c.is_file():
            return c
    return DATA_DIR / PRIMARY_IMAGE_NAME   # does not exist yet -> clear error later


PRIMARY_IMAGE = find_primary_image()

# Section 12 batch folder (was "/content" placeholder in the notebook)
BATCH_IMG_DIR = Path(os.environ.get("BATCH_IMG_DIR") or IMG_DIR)

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_celeba_attr_file() -> Path | None:
    """list_attr_celeba.csv/.txt (CelebA ground-truth attributes, used as AttGAN's source
    attributes). Set CELEBA_ATTR_FILE in .env, or put the file in data/ or next to IMG_DIR."""
    env = os.environ.get("CELEBA_ATTR_FILE", "").strip()
    if env:
        return Path(env) if Path(env).is_file() else None
    dirs = [DATA_DIR, IMG_DIR, IMG_DIR.parent, IMG_DIR.parent.parent]
    if DRIVE_ROOT:
        dirs.append(DRIVE_ROOT)
    for d in dirs:
        for n in ("list_attr_celeba.csv", "list_attr_celeba.txt"):
            try:
                if (d / n).is_file():
                    return d / n
            except OSError:
                pass
    return None


CELEBA_ATTR_FILE = find_celeba_attr_file()

# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------
DEVICE = os.environ.get("DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
HAS_CUDA = DEVICE.startswith("cuda")


def summary() -> None:
    print(f"PROJECT_ROOT : {PROJECT_ROOT}")
    print(f"DEVICE       : {DEVICE}" + ("" if HAS_CUDA else "   (no CUDA GPU found: everything runs, but slowly)"))
    print(f"DRIVE_ROOT   : {DRIVE_ROOT or 'NOT FOUND (install Google Drive for Desktop or set DRIVE_ROOT)'}")
    print(f"IMG_DIR      : {IMG_DIR}   exists={IMG_DIR.is_dir()}")
    print(f"PRIMARY_IMAGE: {PRIMARY_IMAGE}   exists={PRIMARY_IMAGE.is_file()}")
    print(f"BATCH_IMG_DIR: {BATCH_IMG_DIR}")
    print(f"OUTPUT_DIR   : {OUTPUT_DIR}")
    print(f"CELEBA_ATTRS : {CELEBA_ATTR_FILE or 'not found (AttGAN uses its own classifier, repaired)'}")
