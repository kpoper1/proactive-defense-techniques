"""
Sections 3-5: BiSeNet face parsing, MTCNN detector, mask helpers.

Usage
-----
    from deepfake_defense.face_parsing import FaceParser
    fp = FaceParser()                       # loads BiSeNet + MTCNN once
    parsing, box = fp.parse_face_with_crop(img_bgr)

The module-level functions (build_face_mask, clean_mask, feather_mask, ...)
are identical to the notebook's Section 5.
"""
from __future__ import annotations

import inspect

import cv2
import numpy as np
import torch
from torchvision import transforms

from . import config
from .compat import repo_context

# ---------------------------------------------------------------------------
# Section 5: labels + mask helpers (unchanged)
# ---------------------------------------------------------------------------
# Face-interior labels (CelebAMask-HQ / yakhyo repo)
# 1 skin, 2/3 brows, 4/5 eyes, 10 nose, 11 mouth, 12/13 lips, 17 hair
FACE_LABEL_IDS = [1, 2, 3, 4, 5, 10, 11, 12, 13, 17]

LABELS = {
    "left_eye": 4, "right_eye": 5, "nose": 10, "upper_lip": 12, "lower_lip": 13,
    "mouth": 11, "left_brow": 2, "right_brow": 3, "hair": 17,
}


def mask_centroid(mask):
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    return [float(xs.mean()), float(ys.mean())]


def extract_keypoints(parsing):
    return {name: mask_centroid((parsing == idx).astype(np.uint8)) for name, idx in LABELS.items()}


def get_parsing_box(parsing, label_ids=FACE_LABEL_IDS, pad=5):
    """Compute bounding box from parsing map itself."""
    mask = np.isin(parsing, label_ids)
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    x1, x2 = xs.min(), xs.max()
    y1, y2 = ys.min(), ys.max()
    h, w = parsing.shape[:2]
    return [int(max(0, x1 - pad)), int(max(0, y1 - pad)),
            int(min(w - 1, x2 + pad)), int(min(h - 1, y2 + pad))]


def build_face_mask(parsing):
    return np.isin(parsing, FACE_LABEL_IDS).astype(np.uint8)


def clean_mask(mask):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    return mask


def feather_mask(mask, blur=9):
    """Soft edges so perturbation blends naturally."""
    m = cv2.GaussianBlur(mask.astype(np.float32), (blur, blur), 0)
    return np.clip(m, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Section 3 + 4: BiSeNet + MTCNN
# ---------------------------------------------------------------------------
_to_tensor = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def load_bisenet(device=None, backbone=config.BISENET_BACKBONE,
                 n_classes=config.BISENET_N_CLASSES, weights=config.BISENET_WEIGHTS):
    device = device or config.DEVICE
    with repo_context(config.FACE_PARSING_DIR):
        from models.bisenet import BiSeNet
        params = inspect.signature(BiSeNet.__init__).parameters
        if "num_classes" in params:
            model = BiSeNet(num_classes=n_classes, backbone_name=backbone)
        elif "n_classes" in params:
            model = BiSeNet(n_classes=n_classes, backbone_name=backbone)
        else:
            model = BiSeNet(n_classes)
    if not weights.is_file():
        raise FileNotFoundError(f"{weights} missing. Run  python scripts/setup_models.py")
    state = torch.load(str(weights), map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    state = {k.replace("module.", ""): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"BiSeNet ({backbone}) loaded. Missing keys: {len(missing)}  Unexpected keys: {len(unexpected)}")
    return model.to(device).eval()


class FaceParser:
    """Holds BiSeNet + MTCNN (the notebook's `model` and `mtcnn` globals)."""

    def __init__(self, device=None):
        from facenet_pytorch import MTCNN
        self.device = device or config.DEVICE
        self.bisenet = load_bisenet(self.device)
        self.mtcnn = MTCNN(keep_all=False, device=self.device)
        print("parse_face / parse_face_with_crop (MTCNN + BiSeNet) ready.")

    # Section 3
    def parse_face(self, img_bgr):
        """Run BiSeNet on an image. Returns parsing map (H, W) of class ids."""
        h, w = img_bgr.shape[:2]
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        inp = cv2.resize(img_rgb, (512, 512), interpolation=cv2.INTER_LINEAR)
        x = _to_tensor(inp).unsqueeze(0).to(self.device)
        with torch.no_grad():
            out = self.bisenet(x)
            if isinstance(out, (list, tuple)):
                out = out[0]
            if out.ndim == 4:
                out = out.squeeze(0)
            parsing = out.argmax(0).cpu().numpy().astype(np.uint8)
        return cv2.resize(parsing, (w, h), interpolation=cv2.INTER_NEAREST)

    # Section 4
    def parse_face_with_crop(self, img_bgr, margin=0.25):
        """Returns (full_parsing (H,W), face_box [x1,y1,x2,y2]) or (None, None)."""
        H, W = img_bgr.shape[:2]
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        box, _ = self.mtcnn.detect(img_rgb)
        if box is None:
            return None, None
        x1, y1, x2, y2 = box[0]
        bw, bh = (x2 - x1), (y2 - y1)
        x1 = max(0, int(x1 - margin * bw))
        y1 = max(0, int(y1 - margin * bh))
        x2 = min(W, int(x2 + margin * bw))
        y2 = min(H, int(y2 + margin * bh))
        crop_parsing = self.parse_face(img_bgr[y1:y2, x1:x2])
        full_parsing = np.zeros((H, W), dtype=np.uint8)
        full_parsing[y1:y2, x1:x2] = crop_parsing
        return full_parsing, [x1, y1, x2, y2]

    def crop_first_mask(self, img_bgr, size, margin=0.25, blur=11):
        """Crop-first pipeline used by Sections 9/12/13d/15b:
        returns (box, crop_rgb, crop_mask_feathered, img_size, mask_size) or None."""
        full_parsing, box = self.parse_face_with_crop(img_bgr, margin=margin)
        if box is None:
            return None
        x1, y1, x2, y2 = box
        crop_rgb = cv2.cvtColor(img_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
        crop_mask = feather_mask(clean_mask(build_face_mask(full_parsing[y1:y2, x1:x2])), blur=blur)
        img_s = cv2.resize(crop_rgb, (size, size), interpolation=cv2.INTER_AREA)
        mask_s = cv2.resize(crop_mask, (size, size), interpolation=cv2.INTER_NEAREST)
        return box, crop_rgb, crop_mask, img_s, mask_s, full_parsing
