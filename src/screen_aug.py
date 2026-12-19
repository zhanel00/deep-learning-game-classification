""""Photo of a screen" augmentations (training images only).

Why: the model learns from clean screenshots but is used on phone photos of a monitor, TV or handheld. The error
analysis of the pilot model on phone dev showed confusions when the photo contains the monitor bezel and the room,
dark scenes and glare. These transforms "spoil" a clean screenshot so that it looks like such a photo.
Validation images and phone photos are never augmented.

Order (the corner is already masked, see data.mask_corner):
  ScreenBorder -> RandomPerspective -> RandomResizedCrop -> Glare -> Moire
  -> ColorJitter + RandomGamma -> GaussianBlur -> JPEG -> ToTensor / Normalize

All transforms are classes defined at module level: on Windows the DataLoader workers are separate processes and
must be able to import every transform from this file.
"""
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from torchvision import transforms
from torchvision.transforms import functional as TF
from torchvision.transforms import v2

from data import IMG_SIZE, MEAN, STD


class ScreenBorder:
    """Monitor bezel + "room" around it.

    1) a dark bezel: almost black, 2-6 % of the image width;
    2) an outer margin (the room): 3-15 % on each side, drawn separately for each side, filled either with a random
       dark grey/brown colour or with a blurred, darkened, colour-shifted copy of the image (like the screen's glow on a wall).
    """

    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, img):
        if random.random() >= self.p:
            return img                                     # with probability 1 - p: unchanged
        w, h = img.size
        b = max(1, int(random.uniform(0.02, 0.06) * w))    # bezel thickness in pixels
        dark = random.randint(5, 30)                        # "almost black"
        bezel = Image.new("RGB", (w + 2 * b, h + 2 * b), (dark, dark, dark))
        bezel.paste(img, (b, b))                            # the screen inside the bezel

        bw, bh = bezel.size
        left, right = (int(random.uniform(0.03, 0.15) * bw) for _ in range(2))
        top, bottom = (int(random.uniform(0.03, 0.15) * bh) for _ in range(2))
        size = (bw + left + right, bh + top + bottom)
        if random.random() < 0.5:
            # variant A: a plain "wall", dark to medium grey-brown
            v = random.randint(10, 110)
            room = Image.new("RGB", size, tuple(int(v * random.uniform(0.8, 1.2)) for _ in range(3)))
        else:
            # variant B: a blurred, darkened copy of the image with a colour shift
            room = img.resize(size).filter(ImageFilter.GaussianBlur(radius=25))
            arr = np.asarray(room, dtype=np.float32)
            arr *= random.uniform(0.15, 0.45)                                # darker
            arr *= np.array([random.uniform(0.8, 1.2) for _ in range(3)])    # colour shift per channel
            room = Image.fromarray(arr.clip(0, 255).astype(np.uint8))
        room.paste(bezel, (left, top))
        return room


class Glare:
    """A soft white elliptical spot, like a lamp or a window reflected in the screen (opacity 0.15-0.5)."""

    def __init__(self, p=0.4):
        self.p = p

    def __call__(self, img):
        if random.random() >= self.p:
            return img
        w, h = img.size
        rx, ry = random.uniform(0.1, 0.4) * w, random.uniform(0.1, 0.4) * h   # half-axes of the ellipse
        cx, cy = random.uniform(0, w), random.uniform(0, h)                    # centre
        mask = Image.new("L", (w, h), 0)
        ImageDraw.Draw(mask).ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=255)
        mask = mask.filter(ImageFilter.GaussianBlur(radius=max(rx, ry) / 2))    # soft edges
        alpha = random.uniform(0.15, 0.5)
        mask = mask.point(lambda v: int(v * alpha))                             # strength of the glare
        return Image.composite(Image.new("RGB", (w, h), (255, 255, 255)), img, mask)


class Moire:
    """Moire: faint sine stripes (interference of the screen pixels with the camera sensor).
    Period 3-8 px, random angle, amplitude 3-10 of 255."""

    def __init__(self, p=0.3):
        self.p = p

    def __call__(self, img):
        if random.random() >= self.p:
            return img
        w, h = img.size
        period = random.uniform(3, 8)
        angle = random.uniform(0, np.pi)
        amp = random.uniform(3, 10)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        wave = amp * np.sin(2 * np.pi * (xx * np.cos(angle) + yy * np.sin(angle)) / period)
        arr = np.asarray(img, dtype=np.float32) + wave[..., None]   # the same stripes in every channel
        return Image.fromarray(arr.clip(0, 255).astype(np.uint8))


class RandomGamma:
    """Random gamma 0.7-1.4: phones stretch shadows and highlights differently."""

    def __init__(self, lo=0.7, hi=1.4):
        self.lo, self.hi = lo, hi

    def __call__(self, img):
        return TF.adjust_gamma(img, random.uniform(self.lo, self.hi))


def screen_train_tf(size=IMG_SIZE, extra=False):
    """The full training transform.

    extra=True (a tuning variant): stronger versions of what the model turned out to be sensitive to in the corruption
    analysis: blur (p 0.5, sigma up to 3), grayscale (p 0.2) and JPEG (quality 20-90, p 0.6).
    """
    if extra:
        blur = transforms.RandomApply([transforms.GaussianBlur(9, sigma=(0.1, 3.0))], p=0.5)
        jpeg = v2.RandomApply([v2.JPEG(quality=(20, 90))], p=0.6)
    else:
        blur = transforms.RandomApply([transforms.GaussianBlur(5, sigma=(0.1, 1.5))], p=0.3)   # out of focus
        jpeg = v2.RandomApply([v2.JPEG(quality=(40, 90))], p=0.5)                              # phone compression
    steps = [
        ScreenBorder(p=0.5),                                                     # bezel + room
        transforms.RandomPerspective(distortion_scale=0.3, p=0.5),               # shot at an angle
        transforms.RandomResizedCrop(size, scale=(0.35, 1.0), ratio=(0.6, 1.8)),  # framing
        Glare(p=0.4),
        Moire(p=0.3),
        transforms.ColorJitter(0.4, 0.4, 0.4, hue=0.03),                         # brightness / contrast / saturation / hue
        RandomGamma(0.7, 1.4),
    ]
    if extra:
        steps.append(transforms.RandomGrayscale(p=0.2))
    steps += [blur, jpeg, transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    return transforms.Compose(steps)
