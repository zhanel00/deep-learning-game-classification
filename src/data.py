"""Images in, tensors out: class names, the corner mask, the evaluation transform and the two datasets.

Everything that decides what the model sees is defined here once and imported by training, evaluation and the notebook.
The datasets live in a .py file (not in a notebook cell) because on Windows every DataLoader worker is a new process
that has to import the Dataset class from a file.
"""
import csv
from pathlib import Path

from PIL import Image, ImageDraw
from torch.utils.data import Dataset
from torchvision import transforms

from paths import PHONE, PHONE_SPLIT, TD, WEB_SPLIT

# ----------------------------------------------------------------------------------------------- classes
OOD = "ood_other_games"  # phone photos of games the model does not know; never a training class
SHORT = {"baldurs_gate_3": "BG3", "genshin_impact": "Genshin", "honkai_star_rail": "HSR",
         "metaphor_refantazio": "Metaphor", "oblivion": "Oblivion", "onimusha_wots": "Onimusha",
         "pathfinder_wotr": "Pathfinder", "persona3_reload": "P3R", "persona5_royal": "P5R",
         "phantom_blade_zero": "PBZ", "skyrim": "Skyrim", OOD: "OOD"}

# ------------------------------------------------------------------------------------- image constants
MEAN = [0.485, 0.456, 0.406]  # ImageNet channel means: every pretrained model expects this normalisation
STD = [0.229, 0.224, 0.225]
IMG_SIZE = 224                # input size of all models
RESIZE_RATIO = 256 / 224      # evaluation: resize the short side to 256, then take the central 224 crop

# The bottom-right corner holds a channel watermark on some YouTube frames and the player UID in Genshin.
# It is painted over in EVERY image (train, val, phone), so the model cannot learn "badge in the corner -> game X".
MASK_X0, MASK_Y0 = 0.84, 0.88       # the mask covers x 84-100 % and y 88-100 % of the image
MASK_COLOR = (124, 116, 104)        # mean ImageNet colour = about 0 after normalisation


def mask_corner(img):
    """Paint the bottom-right corner grey (in place) and return the image."""
    w, h = img.size
    ImageDraw.Draw(img).rectangle([int(MASK_X0 * w), int(MASK_Y0 * h), w, h], fill=MASK_COLOR)
    return img


def eval_transform(size=IMG_SIZE):
    """Deterministic transform for validation, phone photos and inference: resize, centre crop, normalise."""
    return transforms.Compose([
        transforms.Resize(round(size * RESIZE_RATIO)),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


# ------------------------------------------------------------------------------------------- splits
def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def web_rows(split=None, split_file=WEB_SPLIT):
    """Rows of the web split (columns path, class, source, group, split); split = 'train' / 'val' / 'gap' / None."""
    return [r for r in read_csv(split_file) if split is None or r["split"] == split]


def class_names(split_file=WEB_SPLIT):
    """The 11 training classes, sorted: index i of the model output = class_names()[i]."""
    return sorted({r["class"] for r in web_rows("train", split_file)})


def dev_rows():
    """Phone DEV rows only. The phone TEST rows are never returned, so no code path can read a test photo."""
    rows = [r for r in read_csv(PHONE_SPLIT) if r["split"] == "dev"]
    assert rows and all(r["split"] == "dev" for r in rows)
    return rows


def test_rows(unlocked=False):
    """Phone TEST rows. Only scripts/5_test/evaluate_test.py calls this, after demo_utils.assert_test_unlocked()
    has checked that the git tag test-set-v1 exists (it passes unlocked=True)."""
    assert unlocked, "the phone test set is locked: run scripts/5_test/evaluate_test.py (needs git tag test-set-v1)"
    return [r for r in read_csv(PHONE_SPLIT) if r["split"] == "test"]


def load_web(row, root=TD):
    return Image.open(Path(root) / row["path"]).convert("RGB")


def load_dev(row):
    """A redacted dev photo (UIDs blurred, already upright, no EXIF)."""
    assert row["split"] == "dev"
    return Image.open(PHONE / row["file"]).convert("RGB")


def load_phone(row):
    """A redacted phone photo of either split (used by the one-time test evaluation)."""
    return Image.open(PHONE / row["file"]).convert("RGB")


# ------------------------------------------------------------------------------------------- datasets
class ScreenshotDataset(Dataset):
    """Web images: one split row -> (tensor, class index). The corner mask is applied before the transform."""

    def __init__(self, rows, class_to_idx, transform, root=TD):
        self.rows = rows
        self.class_to_idx = class_to_idx
        self.transform = transform
        self.root = Path(root)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        img = mask_corner(load_web(row, self.root))
        return self.transform(img), self.class_to_idx[row["class"]]


class ImageListDataset(Dataset):
    """Images already in memory (e.g. corrupted copies, a new photo): mask + transform, like every other dataset."""

    def __init__(self, images, transform):
        self.images = images
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.transform(mask_corner(self.images[i].copy())), i


class PhoneDevDataset(Dataset):
    """Phone dev photos: one row -> (tensor, row index). Labels are kept outside (OOD photos have no class index)."""

    def __init__(self, rows, transform):
        self.rows = rows
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        img = mask_corner(load_dev(self.rows[i]))
        return self.transform(img), i


class PhoneTestDataset(PhoneDevDataset):
    """Phone test photos (rows from test_rows(unlocked=True) only)."""

    def __getitem__(self, i):
        img = mask_corner(load_phone(self.rows[i]))
        return self.transform(img), i
