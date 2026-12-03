"""
Section 26: InSwapper (insightface inswapper_128, the swapper behind roop / FaceFusion)
as a SECOND, fully black-box face swapper, plus ONNX identity encoders.

Why InSwapper: SimSwap conditions on netArc, which our attack has in the loop, so
SimSwap is a shared-component target. InSwapper conditions on a DIFFERENT ArcFace
(w600k_r50, WebFace600K) and finds faces with its OWN detector (SCRFD det_10g),
so neither its encoder nor its detector is ever in the loop: it is the honest
black-box swapper test.

No `insightface` pip package (it needs a C++ compiler on Windows): the three ONNX
models are run with onnxruntime and the small amount of insightface glue (SCRFD
decoding, norm_crop, emap latent, paste-back) is re-implemented here, following
insightface/python-package (model_zoo/scrfd.py, arcface_onnx.py, inswapper.py,
utils/face_align.py).
Those re-implemented helpers are adapted from InsightFace
(https://github.com/deepinsight/insightface, by Jia Guo and Jiankang Deng), whose code is
released under the MIT License; see the LICENSE file of that repository.

Licence: insightface releases these models for non-commercial research only.

Files (scripts/setup_models.py --only inswapper puts them in external/insightface/):
    inswapper_128.onnx   swapper
    det_10g.onnx         SCRFD-10G detector        (buffalo_l)
    w600k_r50.onnx       ArcFace R50, WebFace600K  (buffalo_l)  InSwapper's encoder
    glintr100.onnx       ArcFace R100, Glint360K   (antelopev2) for the IN-LOOP ensemble only
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from skimage import transform as sk_tf

from . import config

ARCFACE_DST = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                        [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)


def _ort():
    import onnxruntime as ort
    return ort


def _session(path):
    ort = _ort()
    prov = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
    so = ort.SessionOptions()
    so.log_severity_level = 3            # silence the "unused initializer" warning on inswapper
    return ort.InferenceSession(str(path), sess_options=so, providers=prov)


# ---------------------------------------------------------------------------
# face_align.py
# ---------------------------------------------------------------------------
def estimate_norm(kps, image_size=112):
    """insightface face_align.estimate_norm (mode 'arcface')."""
    assert kps.shape == (5, 2) and (image_size % 112 == 0 or image_size % 128 == 0)
    if image_size % 112 == 0:
        ratio, diff_x = image_size / 112.0, 0.0
    else:
        ratio = image_size / 128.0
        diff_x = 8.0 * ratio
    dst = ARCFACE_DST * ratio
    dst[:, 0] += diff_x
    t = sk_tf.SimilarityTransform()
    t.estimate(np.asarray(kps, np.float32), dst)
    return t.params[0:2, :]


def norm_crop(img, kps, image_size=112):
    M = estimate_norm(kps, image_size)
    return cv2.warpAffine(img, M, (image_size, image_size), borderValue=0.0), M


# ---------------------------------------------------------------------------
# SCRFD detector (model_zoo/scrfd.py, det_10g: 3 strides, 2 anchors, with kps)
# ---------------------------------------------------------------------------
def _nms(dets, thresh):
    x1, y1, x2, y2, s = dets.T
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order, keep = s.argsort()[::-1], []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1, yy1 = np.maximum(x1[i], x1[order[1:]]), np.maximum(y1[i], y1[order[1:]])
        xx2, yy2 = np.minimum(x2[i], x2[order[1:]]), np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1 + 1) * np.maximum(0.0, yy2 - yy1 + 1)
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[np.where(ovr <= thresh)[0] + 1]
    return keep


class SCRFD:
    def __init__(self, path, input_size=(640, 640), thresh=0.5, nms=0.4):
        self.s = _session(path)
        self.inp = self.s.get_inputs()[0].name
        self.outs = [o.name for o in self.s.get_outputs()]
        assert len(self.outs) == 9, "expected SCRFD with keypoints (det_10g / scrfd_10g_bnkps)"
        self.input_size, self.thresh, self.nms = input_size, thresh, nms
        self.strides, self.na, self._centers = (8, 16, 32), 2, {}

    def detect(self, img_rgb):
        """Returns (boxes (N,5) [x1,y1,x2,y2,score], kps (N,5,2)), largest-score first; full-image px."""
        H, W = img_rgb.shape[:2]
        iw, ih = self.input_size
        im_ratio, model_ratio = H / W, ih / iw
        if im_ratio > model_ratio:
            nh, nw = ih, int(ih / im_ratio)
        else:
            nw, nh = iw, int(iw * im_ratio)
        scale = nh / H
        det_img = np.zeros((ih, iw, 3), np.uint8)
        det_img[:nh, :nw] = cv2.resize(img_rgb, (nw, nh))
        # insightface: blobFromImage(BGR, 1/128, mean 127.5, swapRB=True) == RGB here
        blob = ((det_img.astype(np.float32) - 127.5) / 128.0).transpose(2, 0, 1)[None]
        outs = self.s.run(self.outs, {self.inp: blob})
        scores_l, boxes_l, kps_l = [], [], []
        for i, st in enumerate(self.strides):
            sc, bb, kp = outs[i], outs[i + 3] * st, outs[i + 6] * st
            h, w = ih // st, iw // st
            key = (h, w, st)
            if key not in self._centers:
                c = np.stack(np.mgrid[:h, :w][::-1], axis=-1).astype(np.float32)
                c = (c * st).reshape(-1, 2)
                self._centers[key] = np.stack([c] * self.na, axis=1).reshape(-1, 2)
            c = self._centers[key]
            pos = np.where(sc[:, 0] >= self.thresh)[0]
            box = np.stack([c[:, 0] - bb[:, 0], c[:, 1] - bb[:, 1], c[:, 0] + bb[:, 2], c[:, 1] + bb[:, 3]], -1)
            k = np.stack([c[:, i % 2] + kp[:, i] for i in range(10)], -1).reshape(-1, 5, 2)
            scores_l.append(sc[pos, 0]); boxes_l.append(box[pos] / scale); kps_l.append(k[pos] / scale)
        scores = np.concatenate(scores_l)
        if scores.size == 0:
            return np.zeros((0, 5), np.float32), np.zeros((0, 5, 2), np.float32)
        order = scores.argsort()[::-1]
        dets = np.hstack([np.concatenate(boxes_l), scores[:, None]]).astype(np.float32)[order]
        kps = np.concatenate(kps_l)[order]
        keep = _nms(dets, self.nms)
        return dets[keep], kps[keep]

    def best(self, img_rgb):
        """kps (5,2) of the most confident face, or None (= the swapper finds no face)."""
        d, k = self.detect(img_rgb)
        return None if len(d) == 0 else k[0]


# ---------------------------------------------------------------------------
# ArcFace ONNX (arcface_onnx.py): 112 crop, (x - 127.5) / 127.5, RGB
# ---------------------------------------------------------------------------
class ArcFaceONNX:
    def __init__(self, path):
        self.s = _session(path)
        self.inp = self.s.get_inputs()[0].name

    def embed_aligned(self, aligned112_rgb):
        x = ((aligned112_rgb.astype(np.float32) - 127.5) / 127.5).transpose(2, 0, 1)[None]
        e = self.s.run(None, {self.inp: x})[0][0]
        return e / (np.linalg.norm(e) + 1e-12)

    def embed(self, img_rgb, kps):
        return self.embed_aligned(norm_crop(img_rgb, kps, 112)[0])


# ---------------------------------------------------------------------------
# InSwapper (inswapper.py)
# ---------------------------------------------------------------------------
class InSwapper:
    def __init__(self, path):
        import onnx
        from onnx import numpy_helper
        m = onnx.load(str(path))
        self.emap = numpy_helper.to_array(m.graph.initializer[-1])     # (512, 512)
        del m
        self.s = _session(path)
        self.in_names = [i.name for i in self.s.get_inputs()]          # target, source
        self.size = 128

    def latent(self, normed_emb):
        l = normed_emb.reshape(1, -1) @ self.emap
        return (l / np.linalg.norm(l)).astype(np.float32)

    def swap_aligned(self, aligned128_rgb, normed_emb):
        blob = (aligned128_rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        out = self.s.run(None, {self.in_names[0]: blob, self.in_names[1]: self.latent(normed_emb)})[0][0]
        return np.clip(out.transpose(1, 2, 0) * 255.0, 0, 255).astype(np.uint8)

    @staticmethod
    def paste_mask(shape, M):
        """The region paste_back actually overwrites, as a [0,1] map.

        Everything OUTSIDE this region is the target image untouched, so a metric
        that averages over a larger area measures the input perturbation itself
        rather than any change the swapper made. Section 26b scores InSwapper-B
        inside this mask for exactly that reason."""
        H, W = shape[:2]
        IM = cv2.invertAffineTransform(M)
        m = cv2.warpAffine(np.full((128, 128), 255, np.uint8), IM, (W, H), borderValue=0.0)
        m = (m > 20).astype(np.uint8) * 255
        ys, xs = np.where(m > 0)
        if len(ys) == 0:
            return np.zeros((H, W), np.float32)
        size = int(np.sqrt((ys.max() - ys.min()) * (xs.max() - xs.min())))
        k = max(size // 10, 10)
        m = cv2.erode(m, np.ones((k, k), np.uint8), iterations=1)
        b = max(size // 20, 5)
        return cv2.GaussianBlur(m, (2 * b + 1, 2 * b + 1), 0).astype(np.float32) / 255.0

    @classmethod
    def paste_back(cls, target_rgb, fake128, M):
        """Simplified insightface paste-back: inverse warp + eroded, blurred mask."""
        H, W = target_rgb.shape[:2]
        IM = cv2.invertAffineTransform(M)
        fake = cv2.warpAffine(fake128, IM, (W, H), borderValue=0.0).astype(np.float32)
        m = cls.paste_mask(target_rgb.shape, M)[..., None]
        if m.max() <= 0:
            return target_rgb.copy()
        out = m * fake + (1 - m) * target_rgb.astype(np.float32)
        return np.clip(out, 0, 255).astype(np.uint8)

    def swap(self, target_rgb, target_kps, normed_emb, paste=True):
        """Returns (full image with the swap pasted back (or None), aligned 128 output, M)."""
        al, M = norm_crop(target_rgb, target_kps, self.size)
        fake = self.swap_aligned(al, normed_emb)
        return (self.paste_back(target_rgb, fake, M) if paste else None), fake, M


class InSwapperPipeline:
    """detector + InSwapper's encoder + swapper, i.e. what an attacker runs."""

    def __init__(self, d=None):
        d = config.INSW_DIR if d is None else d
        miss = [p for p in (config.INSW_SWAPPER, config.INSW_DET, config.INSW_REC) if not p.is_file()]
        if miss:
            raise FileNotFoundError("Missing " + ", ".join(str(m) for m in miss) +
                                    "\nRun:  python scripts\\setup_models.py --only inswapper")
        self.det = SCRFD(config.INSW_DET)
        self.rec = ArcFaceONNX(config.INSW_REC)
        self.swapper = InSwapper(config.INSW_SWAPPER)
        print("InSwapper pipeline ready: SCRFD det_10g + ArcFace w600k_r50 + inswapper_128 "
              f"(onnxruntime: {self.swapper.s.get_providers()[0]})")


# 128 aligned (arcface template + 8 px x-offset) -> 224 ArcFace frame (template x2)
A128_TO_224 = np.array([[224 / 128, 0, -8 * 224 / 128], [0, 224 / 128, 0]], np.float32)


def aligned128_to_224(img128):
    return cv2.warpAffine(img128, A128_TO_224, (224, 224), borderValue=0)


# ---------------------------------------------------------------------------
# ONNX recognition model -> differentiable torch module (for the in-loop ensemble)
# ---------------------------------------------------------------------------
def onnx_encoder_to_torch(path, device):
    """ArcFace ONNX (insightface layout) -> frozen torch module via onnx2torch.
    Returns f([0,1] RGB (B,3,224,224) ArcFace-aligned) -> L2-normalized embedding."""
    import onnx
    from onnx2torch import convert
    # onnx.load first, NOT convert(path): given a path, onnx2torch writes a temp file
    # beside the model and reopens it while the handle is still open, which Windows
    # refuses (PermissionError). With a ModelProto it infers shapes in memory instead.
    m = convert(onnx.load(str(path))).eval().to(device)
    for p in m.parameters():
        p.requires_grad_(False)

    def f(x01_224):
        x = F.interpolate(x01_224, size=(112, 112), mode="bilinear", align_corners=False)
        return F.normalize(m(x * 2.0 - 1.0), p=2, dim=1)      # (255x - 127.5) / 127.5
    f.module = m
    return f
