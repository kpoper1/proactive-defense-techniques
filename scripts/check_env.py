"""
Section 2 'VERSION VERIFICATION' for the local environment + path check.

    python scripts/check_env.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

ok = True
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torchvision  # noqa: E402
import PIL  # noqa: E402

print(f"Python     : {sys.version.split()[0]}   (recommended 3.11)")
print(f"NumPy      : {np.__version__}   (need 1.x)")
print(f"PyTorch    : {torch.__version__}")
print(f"Torchvision: {torchvision.__version__}")
print(f"Pillow     : {PIL.__version__}")
print(f"CUDA avail : {torch.cuda.is_available()}"
      + (f"  -> {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else
         "   (CPU only: works, but attacks/SimSwap will be slow)"))

try:
    _ = torch.zeros(3).numpy()
    print("NumPy <-> PyTorch linkage : OK")
except Exception as e:
    ok = False
    print(f"NumPy <-> PyTorch linkage : BROKEN ({e})")
if int(np.__version__.split(".")[0]) >= 2:
    ok = False
    print("!! NumPy >= 2 active -- run:  pip install numpy==1.26.4")

for mod in ["cv2", "kornia", "lpips", "skimage", "scipy", "facenet_pytorch", "munch",
            "gdown", "torchsummary", "matplotlib"]:
    try:
        __import__(mod)
        print(f"  import {mod:<16} OK")
    except Exception as e:
        ok = False
        print(f"  import {mod:<16} FAILED: {e}")

print()
from deepfake_defense import config  # noqa: E402
config.summary()
print("\nEnvironment OK." if ok else "\nFix the items above, then re-run.")
