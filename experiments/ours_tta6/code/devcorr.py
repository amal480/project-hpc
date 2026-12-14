"""The 4 development corruptions (level 5 only), applied exactly like the 12 test corruptions of
experiments/features/corruptions.py: one preprocessed frame x (uint8 [224, 224, 3] RGB, short side 256, centre crop
224), the per-frame seed corruptions.frame_seed(video, name, level, frame) (fixed base seed per (video, corruption,
level), a stream per 24 fps frame index), conversion to uint8 by truncation (np.uint8), as both test sources do.

Implementation: the ImageNet-C reference functions (Hendrycks & Dietterich 2019), copied from
  reference_src/hendrycks_make_imagenet_c.py = hendrycks/robustness, ImageNet-C/create_c/make_imagenet_c.py (master)
  sha256 3868a670617f6b931ad09d5613bf372962a47d17c2de4f15ccaec28feb9fa479
The test pipeline's functions are ImageNet-C functions too (through the copies in Schiappa et al. / Yi et al.), so
the same library is used. The only intended changes, as in corruptions.py: the global np.random calls are replaced by a
RandomState seeded per frame; skimage's removed `multichannel=True` is written as its replacement `channel_axis=-1`.
saturate is also in Yi create_mini_ssv2_c.py:123-133 with the same parameters. Speckle noise is also in Schiappa
video_perturb.py:317-323, but with milder parameters ([.15, .2, .25, .3, .35]); the ImageNet-C original is used here
(see DESIGN.md, open choice 1).
"""
import cv2
import numpy as np
import skimage as sk
from skimage.filters import gaussian

import corruptions as C

LEVEL = 5
PARAMS = {  # level 5 entries of the ImageNet-C 5-level lists (copied below in each function)
    "speckle_noise": 0.6,
    "gaussian_blur": 6,
    "spatter": (0.67, 0.4, 1, 0.65, 1.5, 1),
    "saturate": (20, 0.2),
}
SOURCES = {
    "speckle_noise": "Hendrycks make_imagenet_c.py:270-274 (ImageNet-C)",
    "gaussian_blur": "Hendrycks make_imagenet_c.py:289-293 (ImageNet-C)",
    "spatter": "Hendrycks make_imagenet_c.py:434-486 (ImageNet-C; level 5 = 'mud' branch)",
    "saturate": "Hendrycks make_imagenet_c.py:508-516 (ImageNet-C) = Yi create_mini_ssv2_c.py:123-133",
}
RANDOM = {"speckle_noise", "spatter"}          # the other two are deterministic


def speckle_noise(x, severity, seed):
    # make_imagenet_c.py:270-274: c = [.15, .2, 0.35, 0.45, 0.6][severity - 1]
    c = [.15, .2, 0.35, 0.45, 0.6][severity - 1]
    rs = np.random.RandomState(seed)
    x = np.array(x) / 255.
    return np.clip(x + x * rs.normal(size=x.shape, scale=c), 0, 1) * 255


def gaussian_blur(x, severity, seed=None):
    # make_imagenet_c.py:289-293: c = [1, 2, 3, 4, 6][severity - 1]
    c = [1, 2, 3, 4, 6][severity - 1]
    x = gaussian(np.array(x) / 255., sigma=c, channel_axis=-1)       # was multichannel=True
    return np.clip(x, 0, 1) * 255


def spatter(x, severity, seed):
    # make_imagenet_c.py:434-486
    c = [(0.65, 0.3, 4, 0.69, 0.6, 0),
         (0.65, 0.3, 3, 0.68, 0.6, 0),
         (0.65, 0.3, 2, 0.68, 0.5, 0),
         (0.65, 0.3, 1, 0.65, 1.5, 1),
         (0.67, 0.4, 1, 0.65, 1.5, 1)][severity - 1]
    rs = np.random.RandomState(seed)
    x = np.array(x, dtype=np.float32) / 255.

    liquid_layer = rs.normal(size=x.shape[:2], loc=c[0], scale=c[1])

    liquid_layer = gaussian(liquid_layer, sigma=c[2])
    liquid_layer[liquid_layer < c[3]] = 0
    if c[5] == 0:
        liquid_layer = (liquid_layer * 255).astype(np.uint8)
        dist = 255 - cv2.Canny(liquid_layer, 50, 150)
        dist = cv2.distanceTransform(dist, cv2.DIST_L2, 5)
        _, dist = cv2.threshold(dist, 20, 20, cv2.THRESH_TRUNC)
        dist = cv2.blur(dist, (3, 3)).astype(np.uint8)
        dist = cv2.equalizeHist(dist)
        ker = np.array([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]])
        dist = cv2.filter2D(dist, cv2.CV_8U, ker)
        dist = cv2.blur(dist, (3, 3)).astype(np.float32)

        m = cv2.cvtColor(liquid_layer * dist, cv2.COLOR_GRAY2BGRA)
        m /= np.max(m, axis=(0, 1))
        m *= c[4]

        # water is pale turqouise
        color = np.concatenate((175 / 255. * np.ones_like(m[..., :1]),
                                238 / 255. * np.ones_like(m[..., :1]),
                                238 / 255. * np.ones_like(m[..., :1])), axis=2)

        color = cv2.cvtColor(color, cv2.COLOR_BGR2BGRA)
        x = cv2.cvtColor(x, cv2.COLOR_BGR2BGRA)

        return cv2.cvtColor(np.clip(x + m * color, 0, 1), cv2.COLOR_BGRA2BGR) * 255
    else:
        m = np.where(liquid_layer > c[3], 1, 0)
        m = gaussian(m.astype(np.float32), sigma=c[4])
        m[m < 0.8] = 0

        # mud brown
        color = np.concatenate((63 / 255. * np.ones_like(x[..., :1]),
                                42 / 255. * np.ones_like(x[..., :1]),
                                20 / 255. * np.ones_like(x[..., :1])), axis=2)

        color *= m[..., np.newaxis]
        x *= (1 - m[..., np.newaxis])

        return np.clip(x + color, 0, 1) * 255


def saturate(x, severity, seed=None):
    # make_imagenet_c.py:508-516: c = [(0.3, 0), (0.1, 0), (2, 0), (5, 0.1), (20, 0.2)][severity - 1]
    c = [(0.3, 0), (0.1, 0), (2, 0), (5, 0.1), (20, 0.2)][severity - 1]
    x = np.array(x) / 255.
    x = sk.color.rgb2hsv(x)
    x[:, :, 1] = np.clip(x[:, :, 1] * c[0] + c[1], 0, 1)
    x = sk.color.hsv2rgb(x)
    return np.clip(x, 0, 1) * 255


FUN = {"speckle_noise": speckle_noise, "gaussian_blur": gaussian_blur, "spatter": spatter, "saturate": saturate}


def is_dev(cond):
    name, level = C.parse_condition(cond)
    return name in FUN and level == LEVEL


def apply(x, video, cond, frame):
    """Corrupt one preprocessed frame (uint8 [224, 224, 3]) for a development condition at 24 fps index `frame`."""
    name, level = C.parse_condition(cond)
    assert name in FUN and level == LEVEL, cond
    assert name not in C.TEST_TYPES, f"{name} is a test corruption"
    out = np.uint8(FUN[name](x, level, C.frame_seed(video, name, level, frame)))      # truncation, as ImageNet-C saves
    assert out.dtype == np.uint8 and out.shape == x.shape, (cond, out.dtype, out.shape)
    return out
