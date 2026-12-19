"""Controlled corruptions for the robustness analysis: one "photo of a screen" effect at a time, at 3 strengths.

Unlike screen_aug (random, used for training), these are deterministic given a strength (and a seeded rng where
randomness is needed), so the same web val images can be scored clean and corrupted. Applied to the full image,
before the corner mask and the evaluation transform.
"""
import io

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps
from torchvision.transforms import functional as TF


def gray(img, s):
    """Blend with the grayscale image: s = 0 colour ... 1 fully grey."""
    return Image.blend(img, ImageOps.grayscale(img).convert("RGB"), s)


def bright(img, s):
    return ImageEnhance.Brightness(img).enhance(s)


def contrast(img, s):
    return ImageEnhance.Contrast(img).enhance(s)


def colour(img, s):
    """Warm colour cast: red up by s, blue down by s."""
    a = np.asarray(img, np.float32) * np.array([1 + s, 1.0, 1 - s])
    return Image.fromarray(a.clip(0, 255).astype(np.uint8))


def blur(img, s):
    """Gaussian blur with radius = s * short side (independent of the resolution)."""
    return img.filter(ImageFilter.GaussianBlur(s * min(img.size)))


def jpeg(img, q):
    buffer = io.BytesIO()
    img.save(buffer, "JPEG", quality=q)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def persp(img, s, rng):
    """Move every corner inwards by up to s of the width/height (shot at an angle)."""
    w, h = img.size
    start = [[0, 0], [w, 0], [w, h], [0, h]]
    end = [[int(x + rng.uniform(0, s) * w * (1 if x == 0 else -1)), int(y + rng.uniform(0, s) * h * (1 if y == 0 else -1))]
           for x, y in start]
    return TF.perspective(img, start, end, fill=[20, 20, 20])


def border(img, s):
    """A dark 3 % bezel plus a dark "room" margin of s on every side."""
    w, h = img.size
    b = int(0.03 * w)
    bezel = Image.new("RGB", (w + 2 * b, h + 2 * b), (15, 15, 15))
    bezel.paste(img, (b, b))
    bw, bh = bezel.size
    mx, my = int(s * bw), int(s * bh)
    room = Image.new("RGB", (bw + 2 * mx, bh + 2 * my), (60, 55, 50))
    room.paste(bezel, (mx, my))
    return room


def glare(img, s, rng):
    """A white elliptical spot (half-axes 25 % of the image) of opacity s near the centre."""
    w, h = img.size
    rx, ry = 0.25 * w, 0.25 * h
    cx, cy = rng.uniform(0.3, 0.7) * w, rng.uniform(0.3, 0.7) * h
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(max(rx, ry) / 2)).point(lambda v: int(v * s))
    return Image.composite(Image.new("RGB", (w, h), (255, 255, 255)), img, mask)


def moire(img, s, rng):
    """Sine stripes with a 5 px period, random angle and amplitude s (of 255)."""
    w, h = img.size
    angle = rng.uniform(0, np.pi)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    wave = s * np.sin(2 * np.pi * (xx * np.cos(angle) + yy * np.sin(angle)) / 5.0)
    return Image.fromarray((np.asarray(img, np.float32) + wave[..., None]).clip(0, 255).astype(np.uint8))


CORRUPTIONS = {  # name: (function, [weak, medium, strong], what the strength means)
    "grayscale": (gray, [0.33, 0.67, 1.0], "blend"),
    "brightness": (bright, [1.25, 1.5, 1.8], "factor"),
    "contrast": (contrast, [1.25, 1.5, 2.0], "factor"),
    "colour_shift": (colour, [0.05, 0.1, 0.2], "R+/B-"),
    "blur": (blur, [0.003, 0.006, 0.012], "sigma/short side"),
    "jpeg": (jpeg, [50, 20, 10], "quality"),
    "perspective": (persp, [0.1, 0.2, 0.3], "corner shift"),
    "screen_border": (border, [0.05, 0.1, 0.2], "room margin"),
    "glare": (glare, [0.2, 0.4, 0.6], "alpha"),
    "moire": (moire, [5, 10, 20], "amplitude"),
}
NEEDS_RNG = {"perspective", "glare", "moire"}


def corrupt(name, img, strength, seed):
    """Apply one corruption; the random ones use random.Random(seed) so every image gets its own fixed draw."""
    import random
    fn = CORRUPTIONS[name][0]
    return fn(img, strength, random.Random(seed)) if name in NEEDS_RNG else fn(img, strength)
