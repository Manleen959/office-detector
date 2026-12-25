"""Load a single office object and its box. All box edges use continuous pixels."""
import csv
import math
import random
from pathlib import Path

import torch
from PIL import Image, ImageFilter
from torch.utils.data import Dataset
from torchvision.transforms import ColorJitter, functional as TF

CLASSES = ("Stapler", "Pen", "Pencil", "Glasses")
SIZE = 320
GREY = (114, 114, 114)
JITTER = ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.03)


def _layout(width, height, size):
    scale = size / max(width, height)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    return w, h, scale, (size - w) // 2, (size - h) // 2


def letterbox(image, size=SIZE):
    """Fit the image in a square. Return the image, scale and left/top padding."""
    w, h, scale, left, top = _layout(*image.size, size)
    canvas = Image.new("RGB", (size, size), GREY)
    canvas.paste(image.resize((w, h), Image.Resampling.BILINEAR), (left, top))
    return canvas, scale, left, top


def letterbox_pair(image, box, size=SIZE):
    """Use the actual rounded resize dimensions for the two box axes."""
    width, height = image.size
    w, h, _, left, top = _layout(width, height, size)
    canvas, _, _, _ = letterbox(image, size)
    x0, y0, x1, y1 = box
    return canvas, [left + x0 * w / width, top + y0 * h / height,
                    left + x1 * w / width, top + y1 * h / height]


def hflip(image, box):
    x0, y0, x1, y1 = box
    return image.transpose(Image.Transpose.FLIP_LEFT_RIGHT), [
        image.width - x1, y0, image.width - x0, y1
    ]


def rot90(image, box):
    """Rotate 90 degrees counterclockwise in image coordinates."""
    x0, y0, x1, y1 = box
    return image.transpose(Image.Transpose.ROTATE_90), [
        y0, image.width - x1, y1, image.width - x0
    ]


def _warp(image, box, degrees, scale, dx, dy):
    """Map all four box corners forward and sample the image with the inverse."""
    width, height = image.size
    cx, cy = width / 2, height / 2
    angle = math.radians(degrees)
    c, s = math.cos(angle), math.sin(angle)
    x0, y0, x1, y1 = box
    corners = [(x - cx, y - cy) for x in (x0, x1) for y in (y0, y1)]
    xs = [scale * (c * x - s * y) + cx + dx for x, y in corners]
    ys = [scale * (s * x + c * y) + cy + dy for x, y in corners]
    left, right = max(0, min(xs)), min(width, max(xs))
    top, bottom = max(0, min(ys)), min(height, max(ys))
    visible = max(0, right - left) * max(0, bottom - top)
    area = (max(xs) - min(xs)) * (max(ys) - min(ys))
    if visible < 0.70 * area:
        return image, box

    a, b = c / scale, s / scale
    inverse = (a, b, cx - a * (cx + dx) - b * (cy + dy),
               -b, a, cy + b * (cx + dx) - a * (cy + dy))
    result = image.transform(image.size, Image.Transform.AFFINE, inverse,
                             resample=Image.Resampling.BILINEAR, fillcolor=GREY)
    return result, [left, top, right, bottom]


def affine(image, box):
    return _warp(image, box, random.uniform(-12, 12), random.uniform(0.7, 1.3),
                 random.uniform(-0.15, 0.15) * image.width,
                 random.uniform(-0.15, 0.15) * image.height)


def augment(image, box):
    """Vary a training example in memory. Colour and blur preserve geometry."""
    if random.random() < 0.5:
        image, box = hflip(image, box)
    for _ in range(random.randrange(4)):
        image, box = rot90(image, box)
    if random.random() < 0.8:
        image, box = affine(image, box)
    image = JITTER(image)
    if random.random() < 0.2:
        image = image.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 1.2)))
    return image, box


def _read_table(path, columns):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != columns.split(","):
            raise ValueError(f"Unexpected columns in {path.name}")
        records = {}
        for row in reader:
            name = row["filename"]
            if (None in row or not all(row.values()) or name in records
                    or Path(name).name != name or not name.endswith(".jpg")):
                raise ValueError(f"Invalid or duplicate record for {name!r} in {path.name}")
            records[name] = row
    return records


class OfficeDataset(Dataset):
    """Return an RGB tensor, class index and normalized [cx, cy, width, height].

    The default mean and standard deviation leave pixels in [0, 1] for a
    visual check. Supply training-set statistics for the training pipeline.
    """

    def __init__(self, split, mean=(0., 0., 0.), std=(1., 1., 1.),
                 augment=False, root="data"):
        if split not in ("train", "val", "test"):
            raise ValueError("Choose train, val or test.")
        if augment and split != "train":
            raise ValueError("Only training samples can use augmentation.")
        self.root = Path(root)
        self.mean, self.std = tuple(mean), tuple(std)
        if (len(self.mean) != 3 or len(self.std) != 3
                or not all(math.isfinite(v) for v in self.mean + self.std)
                or min(self.std) <= 0):
            raise ValueError("Expected three RGB means and three positive standard deviations.")
        self.augment = augment
        labels = _read_table(self.root / "annotations.csv", "filename,label,xmin,ymin,xmax,ymax")
        parts = _read_table(self.root / "splits.csv", "filename,split")
        if labels.keys() != parts.keys():
            raise ValueError("The annotation and split files list different photos.")

        self.cache = {}
        self.rows = []
        for name, row in labels.items():
            part = parts[name]["split"]
            if part not in ("train", "val", "test") or row["label"] not in CLASSES:
                raise ValueError(f"Invalid class or split for {name}")
            if part == split:
                self.rows.append(row)
        if not self.rows:
            raise ValueError(f"No photos in {split}")

    def __len__(self):
        return len(self.rows)

    def load_pair(self, index):
        row = self.rows[index]
        with Image.open(self.root / "images" / row["filename"]) as photo:
            image = photo.convert("RGB")
        box = [int(row[key]) for key in ("xmin", "ymin", "xmax", "ymax")]
        if not (0 <= box[0] < box[2] <= image.width and 0 <= box[1] < box[3] <= image.height):
            raise ValueError(f"Invalid box for {row['filename']}")
        return letterbox_pair(image, box)

    def __getitem__(self, index):
        row = self.rows[index]
        if index not in self.cache:
            self.cache[index] = self.load_pair(index)
        image, box = self.cache[index]
        if self.augment:
            image, box = augment(image, box)
        tensor = TF.normalize(TF.to_tensor(image), self.mean, self.std)
        x0, y0, x1, y1 = box
        target = torch.tensor([(x0 + x1) / 2, (y0 + y1) / 2,
                               x1 - x0, y1 - y0], dtype=torch.float32) / SIZE
        return tensor, CLASSES.index(row["label"]), target
