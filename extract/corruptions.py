"""The 12 corruptions of SPEC.md section 4, at levels 3 and 5.

Every per-frame function takes one frame `x` (uint8 [224, 224, 3] RGB, already resized to short side
256 and centre-cropped to 224, as in Yi et al.) plus a level and an integer seed, and returns uint8
[224, 224, 3].

The code is copied from the two codebases ViTTA cites. Local copies are in reference_src/:
  Yi       = Newbeeyoung/Video-Corruption-Robustness, create_mini_ssv2_c.py (main branch)
             sha256 3a83710026f482fa73beae717177ae7db3ad04c9d55c89cb4f63453e751dfc59
  Schiappa = Maddy12/ActionRecognitionRobustnessEval, core/video_perturb.py (master branch)
             sha256 694dce8470916ae65be6f01fcb257f204172d56ce58969cd115aa5281498eac5
The only intended change: the global `np.random` calls are replaced by a RandomState seeded per
frame (see frame_seed), so every run and machine produces identical corrupted frames.

Conversion to uint8 truncates (np.uint8 / dtype=np.uint8), as both sources do.
"""
import math
import zlib
from io import BytesIO

import cv2
import numpy as np
import skimage.util
from PIL import Image
from scipy.ndimage import zoom as scizoom

# ------------------------------------------------------------------ parameters (SPEC.md section 4)
LEVELS = (3, 5)
PARAMS = {  # name: {level: parameter}; each list below is copied from the source's 5-level list
    "gaussian_noise": {3: 0.18, 5: 0.38},
    "shot_noise":     {3: 50, 5: 15},       # Schiappa (changed 2026-11-27; Yi's were 12 / 3)
    "impulse_noise":  {3: 0.09, 5: 0.27},
    "salt_noise":     {3: 0.09, 5: 0.27},
    "pepper_noise":   {3: 0.09, 5: 0.27},
    "defocus_blur":   {3: (6, 0.5), 5: (10, 0.5)},
    "motion_blur":    {3: (15, 8), 5: (20, 15)},
    "zoom_blur":      {3: "np.arange(1, 1.21, 0.02)", 5: "np.arange(1, 1.31, 0.03)"},
    "rain":           {3: {"n": 770, "L": 60, "darken": 0.7}, 5: {"n": 400, "L": 80, "darken": 0.5}},
    "contrast":       {3: 0.3, 5: 0.1},
    "jpeg":           {3: 15, 5: 7},
    "h265_abr":       {3: 8, 5: 32},
}
SOURCES = {
    "gaussian_noise": "Schiappa video_perturb.py:473-479 (ImageNet-C)",
    "shot_noise": "Schiappa video_perturb.py:465-471 (milder than Yi/ImageNet-C; matches ViTTA's source-only results)",
    "impulse_noise": "Schiappa video_perturb.py:457-463 (ImageNet-C)",
    "salt_noise": "not in either codebase; impulse_noise with mode='salt' (our choice)",
    "pepper_noise": "not in either codebase; impulse_noise with mode='pepper' (our choice)",
    "defocus_blur": "Schiappa video_perturb.py:481-508 (ImageNet-C)",
    "motion_blur": "Schiappa video_perturb.py:521-538 (ImageNet-C, ImageMagick/Wand); numpy re-implementation "
                   "of the ImageMagick kernel after imagecorruptions (Michaelis et al. 2019). UNVERIFIED vs Wand.",
    "zoom_blur": "Schiappa video_perturb.py:427-455 (ImageNet-C)",
    "rain": "Yi create_mini_ssv2_c.py:26-103",
    "contrast": "Yi create_mini_ssv2_c.py:105-111",
    "jpeg": "Schiappa video_perturb.py:510-519 (ImageNet-C)",
    "h265_abr": "Yi create_mini_ssv2_c.py:255-270",
}
TEST_TYPES = ["gaussian_noise", "shot_noise", "impulse_noise", "salt_noise", "pepper_noise",
              "defocus_blur", "motion_blur", "zoom_blur", "rain", "contrast", "jpeg", "h265_abr"]
TUNE_TYPES = ["gaussian_noise", "defocus_blur", "motion_blur", "rain", "contrast", "jpeg", "h265_abr"]
VIDEO_LEVEL = {"h265_abr"}          # applied to the video file with ffmpeg, not per frame


def conditions(split):
    """Condition names per SPEC section 4: clean + <type>_s3/_s5 (12 types on test, 7 on validation)."""
    types = TEST_TYPES if split == "test" else TUNE_TYPES
    return ["clean"] + [f"{t}_s{lv}" for t in types for lv in LEVELS]


def parse_condition(cond):
    """'gaussian_noise_s5' -> ('gaussian_noise', 5); 'clean' -> ('clean', None)."""
    if cond == "clean":
        return "clean", None
    name, lv = cond.rsplit("_s", 1)
    return name, int(lv)


# ------------------------------------------------------------------ seeds (SPEC.md section 4)
def base_seed(video, corruption, severity):
    """Fixed seed per (video, corruption, severity), as the SPEC says."""
    return zlib.crc32(f"{video}|{corruption}|{severity}".encode())


def frame_seed(video, corruption, severity, frame):
    """Per-frame stream derived from the base seed and the frame's index on the 24 fps grid.

    A frame's corruption does not depend on which other frames were corrupted before it, so
    corrupting only the frames the backbone reads (centre and last of each step) gives exactly
    the frames that corrupting every frame would give.
    """
    ss = np.random.SeedSequence([base_seed(video, corruption, severity), int(frame)])
    return int(ss.generate_state(1)[0])


# ------------------------------------------------------------------ noise
def gaussian_noise(x, level, seed):
    # Schiappa video_perturb.py:473-479: c = [.08, .12, 0.18, 0.26, 0.38][sev - 1]
    c = PARAMS["gaussian_noise"][level]
    rs = np.random.RandomState(seed)
    x = np.array(x) / 255.
    return np.uint8(np.clip(x + rs.normal(size=x.shape, scale=c), 0, 1) * 255)


def shot_noise(x, level, seed):
    # Schiappa video_perturb.py:465-471: c = [250, 100, 50, 30, 15][sev - 1]
    # (until 2026-11-27: Yi create_mini_ssv2_c.py:19-23, c = [60, 25, 12, 5, 3])
    c = PARAMS["shot_noise"][level]
    rs = np.random.RandomState(seed)
    x = np.array(x) / 255.
    return np.uint8(np.clip(rs.poisson(x * c) / c, 0, 1) * 255)


def _sk_noise(x, mode, amount, seed):
    # Schiappa video_perturb.py:457-463 (impulse: mode='s&p'); salt/pepper use the same call
    x = skimage.util.random_noise(np.array(x) / 255., mode=mode, amount=amount, rng=seed)
    return np.uint8(np.clip(x, 0, 1) * 255)


def impulse_noise(x, level, seed):
    # Schiappa video_perturb.py:457-463: c = [.03, .06, .09, 0.17, 0.27][sev - 1]
    return _sk_noise(x, "s&p", PARAMS["impulse_noise"][level], seed)


def salt_noise(x, level, seed):
    # Not in either codebase: impulse_noise amounts with mode='salt' (SPEC: our choice)
    return _sk_noise(x, "salt", PARAMS["salt_noise"][level], seed)


def pepper_noise(x, level, seed):
    # Not in either codebase: impulse_noise amounts with mode='pepper' (SPEC: our choice)
    return _sk_noise(x, "pepper", PARAMS["pepper_noise"][level], seed)


# ------------------------------------------------------------------ blur
def disk(radius, alias_blur=0.1, dtype=np.float32):
    # Schiappa video_perturb.py:481-494 (ImageNet-C)
    if radius <= 8:
        L = np.arange(-8, 8 + 1)
        ksize = (3, 3)
    else:
        L = np.arange(-radius, radius + 1)
        ksize = (5, 5)
    X, Y = np.meshgrid(L, L)
    aliased_disk = np.array((X ** 2 + Y ** 2) <= radius ** 2, dtype=dtype)
    aliased_disk /= np.sum(aliased_disk)
    return cv2.GaussianBlur(aliased_disk, ksize=ksize, sigmaX=alias_blur)


def defocus_blur(x, level, seed=None):
    # Schiappa video_perturb.py:496-508: c = [(3, 0.1), (4, 0.5), (6, 0.5), (8, 0.5), (10, 0.5)]
    c = PARAMS["defocus_blur"][level]
    x = np.array(x) / 255.0
    kernel = disk(radius=c[0], alias_blur=c[1])
    channels = [cv2.filter2D(x[:, :, d], -1, kernel) for d in range(3)]
    channels = np.array(channels).transpose((1, 2, 0))
    return np.uint8(np.clip(channels, 0, 1) * 255)


# Motion blur. Schiappa (video_perturb.py:521-538) calls ImageMagick through Wand:
#     MotionImage.motion_blur(radius=c[0], sigma=c[1], angle=np.random.uniform(-45, 45))
# with c = [(10, 3), (15, 5), (15, 8), (15, 12), (20, 15)]. Wand/ImageMagick is not in the Docker image
# and cannot be installed without root, so this is a numpy re-implementation of ImageMagick's
# MotionBlurImage kernel (1-D Gaussian weights along the angle, width 2*radius+1), following the
# `imagecorruptions` package (Michaelis et al. 2019, "Benchmarking Robustness in Object Detection").
# TODO(verify): compare against Wand output on a few frames (e.g. on the laptop) before the paper.
def _gauss(x, mean, sigma):
    return np.exp(-(x - mean) ** 2 / (2 * sigma ** 2)) / (np.sqrt(2 * np.pi) * sigma)


def _motion_kernel(width, sigma):
    k = _gauss(np.arange(width), 0, sigma)
    return k / np.sum(k)


def _shift(image, dx, dy):
    if dx < 0:
        shifted = np.roll(image, shift=image.shape[1] + dx, axis=1)
        shifted[:, dx:] = shifted[:, dx - 1:dx]
    elif dx > 0:
        shifted = np.roll(image, shift=dx, axis=1)
        shifted[:, :dx] = shifted[:, dx:dx + 1]
    else:
        shifted = image
    if dy < 0:
        shifted = np.roll(shifted, shift=image.shape[0] + dy, axis=0)
        shifted[dy:, :] = shifted[dy - 1:dy, :]
    elif dy > 0:
        shifted = np.roll(shifted, shift=dy, axis=0)
        shifted[:dy, :] = shifted[dy:dy + 1, :]
    return shifted


def _motion_blur(x, radius, sigma, angle):
    width = radius * 2 + 1                              # ImageMagick GetOptimalKernelWidth1D
    kernel = _motion_kernel(width, sigma)
    point = (width * np.sin(np.deg2rad(angle)), width * np.cos(np.deg2rad(angle)))
    hypot = math.hypot(point[0], point[1])
    blurred = np.zeros_like(x, dtype=np.float32)
    for i in range(width):
        dy = -math.ceil(((i * point[0]) / hypot) - 0.5)
        dx = -math.ceil(((i * point[1]) / hypot) - 0.5)
        if abs(dy) >= x.shape[0] or abs(dx) >= x.shape[1]:
            break                                       # motion left the image
        blurred = blurred + kernel[i] * _shift(x, dx, dy)
    return blurred


def motion_blur(x, level, seed):
    c = PARAMS["motion_blur"][level]
    rs = np.random.RandomState(seed)
    angle = rs.uniform(-45, 45)                         # Schiappa line 530
    x = _motion_blur(np.array(x), radius=c[0], sigma=c[1], angle=angle)
    return np.uint8(np.clip(x, 0, 255))                 # Schiappa line 536


def clipped_zoom(img, zoom_factor):
    # Schiappa video_perturb.py:444-455 (ImageNet-C)
    h = img.shape[0]
    ch = int(np.ceil(h / zoom_factor))
    top = (h - ch) // 2
    img = scizoom(img[top:top + ch, top:top + ch], (zoom_factor, zoom_factor, 1), order=1)
    trim_top = (img.shape[0] - h) // 2
    return img[trim_top:trim_top + h, trim_top:trim_top + h]


def zoom_blur(x, level, seed=None):
    # Schiappa video_perturb.py:427-442: c[2] = np.arange(1, 1.21, 0.02), c[4] = np.arange(1, 1.31, 0.03)
    c = {3: np.arange(1, 1.21, 0.02), 5: np.arange(1, 1.31, 0.03)}[level]
    x = (np.array(x) / 255.0).astype(np.float32)
    out = np.zeros_like(x)
    for zoom_factor in c:
        out += clipped_zoom(x, zoom_factor)
    x = (x + out) / (len(c) + 1)
    return np.uint8(np.clip(x, 0, 1) * 255.0)


# ------------------------------------------------------------------ weather / digital
def _generate_random_lines(imshape, slant, drop_length, rain_type, rs):
    # Yi create_mini_ssv2_c.py:27-62 (types 3 and 5 only: the levels we use)
    area = imshape[0] * imshape[1]
    if rain_type == 3:
        no_of_drops, drop_length = area // 770, 60
    elif rain_type == 5:
        no_of_drops, drop_length = area // 400, 80
    else:
        raise ValueError(rain_type)
    drops = []
    for _ in range(no_of_drops):
        if slant < 0:
            x = rs.randint(slant, imshape[1])
        else:
            x = rs.randint(0, imshape[1] - slant)
        y = rs.randint(0, imshape[0] - drop_length)
        drops.append((x, y))
    return drops, drop_length


def _rain_process(image, slant, drop_length, drop_color, drop_width, rain_drops, darken):
    # Yi create_mini_ssv2_c.py:64-81, unchanged (including uint8 arithmetic)
    imshape = image.shape
    rain_mask = np.zeros((imshape[0], imshape[1]))
    for rain_drop in rain_drops:
        cv2.line(rain_mask, (rain_drop[0], rain_drop[1]), (rain_drop[0] + slant, rain_drop[1] + drop_length),
                 drop_color, drop_width)
    rain_mask = np.stack((rain_mask, rain_mask, rain_mask), axis=2)
    image_rain = image + np.array(rain_mask * (1 - image / 255.0) * (1 - np.mean(image) / 255.0), dtype=np.uint8)
    blur_rain = cv2.blur(image_rain, (3, 3))
    image_RGB = np.array(blur_rain * rain_mask / 255.0 + image * (1 - rain_mask / 255.0))
    image_RGB = np.array(image_RGB) / 255.
    means = np.mean(image_RGB, axis=(0, 1), keepdims=True)
    return np.array(np.clip((image_RGB - means) * darken + means, 0, 1) * 255, dtype=np.uint8)


def rain(x, level, seed):
    # Yi create_mini_ssv2_c.py:84-103. darken_coefficient = [0.8, 0.8, 0.7, 0.6, 0.5].
    # As in Yi: the random slant (U{-10..9}) only sets where drops start; the lines are drawn with
    # slant_extreme = -1, because rain_process receives slant_extreme, not slant (Yi line 99).
    rs = np.random.RandomState(seed)
    image = np.asarray(x)
    slant_extreme = -1
    slant = rs.randint(-10, 10)
    rain_drops, drop_length = _generate_random_lines(image.shape, slant, 20, level, rs)
    darken = [0.8, 0.8, 0.7, 0.6, 0.5][level - 1]
    return _rain_process(image, slant_extreme, drop_length, (220, 220, 220), 1, rain_drops, darken)


def contrast(x, level, seed=None):
    # Yi create_mini_ssv2_c.py:105-111: c = [0.5, 0.4, .3, .2, .1][severity - 1]
    c = PARAMS["contrast"][level]
    x = np.array(x) / 255.
    means = np.mean(x, axis=(0, 1), keepdims=True)
    return np.array(np.clip((x - means) * c + means, 0, 1) * 255, dtype=np.uint8)   # Yi line 352


def jpeg(x, level, seed=None):
    # Schiappa video_perturb.py:510-519: c = [25, 18, 15, 10, 7][sev - 1], PIL JPEG
    c = PARAMS["jpeg"][level]
    output = BytesIO()
    Image.fromarray(x).save(output, "JPEG", quality=c)
    return np.array(Image.open(output).convert("RGB"))


PER_FRAME = {
    "gaussian_noise": gaussian_noise, "shot_noise": shot_noise, "impulse_noise": impulse_noise,
    "salt_noise": salt_noise, "pepper_noise": pepper_noise, "defocus_blur": defocus_blur,
    "motion_blur": motion_blur, "zoom_blur": zoom_blur, "rain": rain, "contrast": contrast, "jpeg": jpeg,
}


def apply(x, video, cond, frame):
    """Corrupt one preprocessed frame (uint8 [224,224,3]) for condition `cond` at 24 fps index `frame`."""
    name, level = parse_condition(cond)
    if name == "clean" or name in VIDEO_LEVEL:
        return x
    out = PER_FRAME[name](x, level, frame_seed(video, name, level, frame))
    assert out.dtype == np.uint8 and out.shape == x.shape, (cond, out.dtype, out.shape)
    return out


# ------------------------------------------------------------------ H.265 ABR (video level)
# Single-threaded x265: with pools=2 the decoded output differed between identical runs (smoke test,
# 2026-11-26); with these settings 3/3 runs were identical. Threading does not change rate control targets.
X265_PARAMS = "pools=1:frame-threads=1:wpp=0:lookahead-slices=0:lookahead-threads=0:log-level=error"


def h265_abr_cmd(ffmpeg, src, dst, level, container_bit_rate):
    """Yi create_mini_ssv2_c.py:255-270.

    bit_rate = int(float(ffprobe format.bit_rate) / c), c = [2, 4, 8, 16, 32][severity - 1];
    ffmpeg -y -i src -vf crop='iw-mod(iw,2)':'ih-mod(ih,2)' -vcodec libx265 -b:v br -maxrate br -bufsize br dst
    Additions that do not change the video stream's rate control: -an (no audio), fixed x265 thread
    pools, quiet logging.
    """
    c = PARAMS["h265_abr"][level]
    bit_rate = str(int(float(container_bit_rate) / c))
    return [ffmpeg, "-nostdin", "-loglevel", "error", "-y", "-i", src,
            "-vf", "crop='iw-mod(iw,2)':'ih-mod(ih,2)'", "-vcodec", "libx265",
            "-b:v", bit_rate, "-maxrate", bit_rate, "-bufsize", bit_rate,
            "-x265-params", X265_PARAMS, "-an", dst], bit_rate
