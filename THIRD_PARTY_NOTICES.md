# Third-party notices

`src/deepfake_defense/inswapper_model.py` contains a few helper functions (SCRFD decoding,
`norm_crop`, NMS, InSwapper latent and paste-back) re-implemented from InsightFace
(https://github.com/deepinsight/insightface, by Jia Guo and Jiankang Deng). That code is
released under the MIT License; see the LICENSE file of the InsightFace repository.
Those portions remain available under the MIT License.

The target models (SimSwap, InSwapper, GHOST, StarGAN, AttentionGAN, Fixed-Point GAN), the
face-parsing and recognition networks, and the CelebA / CelebA-HQ images are not included in
this repository and keep their own licences.
