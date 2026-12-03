"""
Sections 13a + 13b (+ the differentiable helpers of 14a): SimSwap loader,
MTCNN-based ArcFace alignment to 224, swap wrapper, real JPEG, 224 face mask.

Differences from the Colab version (behaviour is the same):
  * absolute paths for --checkpoints_dir / --Arc_path, so no os.chdir needed
  * runs on CPU too: the one hard-coded torch.device("cuda:0") in
    SimSwap/models/fs_model.py is patched to fall back to CPU
  * `.cuda()` calls replaced with `.to(device)`
"""
from __future__ import annotations

import glob
import os
import re
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from skimage import transform as sk_tf

from . import config
from .compat import repo_context
from .face_parsing import build_face_mask, clean_mask, feather_mask

# Standard ArcFace 112x112 5-point template (lefteye, righteye, nose, lmouth, rmouth)
_ARC_SRC_112 = np.array([
    [38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
    [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)


def patch_simswap_repo(simswap_dir=config.SIMSWAP_DIR) -> None:
    """Idempotent source patches (same as Section 13a step 3, plus CPU fallback)."""
    for py in glob.glob(os.path.join(str(simswap_dir), "**", "*.py"), recursive=True):
        with open(py, "r", encoding="utf-8", errors="ignore") as f:
            src = f.read()
        new = re.sub(r"np\.float(?![0-9_])", "float", src)
        new = re.sub(r"np\.int(?![0-9_])", "int", new)
        new = re.sub(r"np\.bool(?![0-9_])", "bool", new)
        new = new.replace('device = torch.device("cuda:0")',
                          'device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")')
        if new != src:
            with open(py, "w", encoding="utf-8") as f:
                f.write(new)


class SimSwap:
    """Wraps the SimSwap model plus the helpers the notebook defined as globals."""

    def __init__(self, face_parser, device=None):
        self.fp = face_parser
        self.device = device or config.DEVICE
        if not config.SIMSWAP_ARC.is_file() or config.SIMSWAP_ARC.stat().st_size < 1e6:
            raise FileNotFoundError(f"{config.SIMSWAP_ARC} missing/corrupt. Run  python scripts/setup_models.py")
        if not config.SIMSWAP_GEN.is_file():
            raise FileNotFoundError(f"{config.SIMSWAP_GEN} missing. Run  python scripts/setup_models.py")
        patch_simswap_repo()

        with repo_context(config.SIMSWAP_DIR):
            from options.test_options import TestOptions
            from models.models import create_model
            import models as _simswap_models
            assert os.path.abspath(os.path.dirname(_simswap_models.__file__)).startswith(
                str(config.SIMSWAP_DIR.resolve())), "'models' did not resolve to SimSwap"

            old_argv = sys.argv
            sys.argv = ["simswap_vscode.py",
                        "--isTrain", "false",
                        "--name", "people",
                        "--checkpoints_dir", str(config.SIMSWAP_DIR / "checkpoints"),
                        "--Arc_path", str(config.SIMSWAP_ARC),
                        "--pic_a_path", str(config.SIMSWAP_DIR / "demo_file" / "Iron_man.jpg"),
                        "--pic_b_path", str(config.SIMSWAP_DIR / "demo_file" / "Iron_man.jpg"),
                        "--output_path", str(config.OUTPUT_DIR / "simswap"),
                        "--crop_size", "224",
                        "--gpu_ids", "0" if config.HAS_CUDA else "-1"]
            try:
                opt = TestOptions().parse()
            finally:
                sys.argv = old_argv
            opt.isTrain = False
            # arcface_checkpoint.tar is a pickled full module from an older torch
            torch.nn.Module.dump_patches = True
            self.model = create_model(opt)
            self.model.eval()
        print("SimSwap loaded (generator: checkpoints/people/latest_net_G.pth, ArcFace embedded).")

        self._tf_arc = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        self._tf_att = transforms.ToTensor()
        self._mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self._std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    # ---------------- 13b: alignment ----------------
    def align_face_224(self, img_rgb_uint8, landmarks=None):
        """MTCNN 5-point landmarks -> ArcFace similarity transform -> 224x224.
        Returns (aligned_rgb_uint8_224, tform)."""
        if landmarks is None:
            _, _, lms = self.fp.mtcnn.detect(img_rgb_uint8, landmarks=True)
            assert lms is not None, "MTCNN found no face for alignment."
            landmarks = lms[0].astype(np.float32)
        tform = sk_tf.SimilarityTransform()
        tform.estimate(landmarks, _ARC_SRC_112 * (224.0 / 112.0))
        aligned = cv2.warpAffine(img_rgb_uint8, tform.params[:2], (224, 224),
                                 borderValue=0, flags=cv2.INTER_LINEAR)
        return aligned, tform

    @staticmethod
    def warp_with(img_rgb_uint8, tform):
        """Apply an existing alignment transform (keeps clean/protected pixel-aligned)."""
        return cv2.warpAffine(img_rgb_uint8, tform.params[:2], (224, 224),
                              borderValue=0, flags=cv2.INTER_LINEAR)

    # ---------------- 13b: swap (no grad) ----------------
    @torch.no_grad()
    def swap(self, id_rgb_224, att_rgb_224):
        """id gives identity (via ArcFace), att gives pose/attributes.
        RGB uint8 224 in -> RGB float32 [0,1] 224 out."""
        img_id = self._tf_arc(id_rgb_224).unsqueeze(0).to(self.device)
        img_att = self._tf_att(att_rgb_224).unsqueeze(0).to(self.device)
        lat = self.model.netArc(F.interpolate(img_id, size=(112, 112), mode="bilinear", align_corners=False))
        lat = F.normalize(lat, p=2, dim=1)
        out = self.model(img_id, img_att, lat, lat, True)
        out = out[0].detach().float().cpu()
        if out.min() < -0.05:      # defensive: rescale if generator emits [-1,1]
            out = (out + 1.0) / 2.0
        return out.clamp(0, 1).permute(1, 2, 0).numpy()

    # ---------------- 14a: differentiable versions ----------------
    def arc_embed(self, x01_224):
        """Differentiable ArcFace embedding (normalized) from a [0,1] RGB 224 crop."""
        x = (x01_224 - self._mean) / self._std
        x = F.interpolate(x, size=(112, 112), mode="bilinear", align_corners=False)
        return F.normalize(self.model.netArc(x), p=2, dim=1)

    def swap_diff(self, id01_224, att01_224):
        """Differentiable SimSwap: identity from id, attributes from att. [0,1] -> [0,1]."""
        img_id = (id01_224 - self._mean) / self._std
        lat = self.arc_embed(id01_224)
        out = self.model(img_id, att01_224, lat, lat, True)
        if out.min() < -0.05:
            out = (out + 1.0) / 2.0
        return out.clamp(0, 1)

    # ---------------- 13b: mask ----------------
    def face_mask_224(self, rgb_224):
        """BiSeNet face-interior mask on the aligned 224 crop."""
        parsing = self.fp.parse_face(cv2.cvtColor(rgb_224, cv2.COLOR_RGB2BGR))
        m = feather_mask(clean_mask(build_face_mask(parsing)), blur=11)
        if m.shape[:2] != (224, 224):
            m = cv2.resize(m, (224, 224), interpolation=cv2.INTER_LINEAR)
        return np.clip(m, 0, 1).astype(np.float32)


def jpeg_real(img_rgb_uint8, quality):
    """Real (non-differentiable) JPEG round-trip for evaluation-time compression."""
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img_rgb_uint8, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
