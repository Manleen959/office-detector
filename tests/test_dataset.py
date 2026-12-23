"""Run python -m unittest discover -s tests from the project root.

All fixtures are temporary pixel masks. No user photos are needed.
"""
import random
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from src.dataset import (CLASSES, GREY, SIZE, OfficeDataset, _warp, augment,
                         hflip, letterbox_pair, rot90)


def mask(size, edges):
    image = Image.new("RGB", size, GREY)
    image.paste("white", tuple(edges))
    return image


def visible_edges(image):
    return image.getchannel("R").point(lambda v: 255 if v > 184 else 0).getbbox()


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.box = [36, 60, 200, 113]
        self.image = mask((SIZE, SIZE), self.box)

    def test_odd_dimension_letterbox(self):
        for w, h in [(640, 357), (357, 640), (640, 480), (288, 640)]:
            box = [0, 0, w, h]
            image, mapped = letterbox_pair(mask((w, h), box), box)
            self.assertEqual(image.size, (SIZE, SIZE))
            self.assertEqual(tuple(mapped), visible_edges(image))
            self.assertEqual(image.getpixel((0, 0)), GREY)

    def test_flip_and_rotation_match_pixels_and_round_trip(self):
        for transform, count in [(hflip, 2), (rot90, 4)]:
            image, box = self.image, self.box
            for _ in range(count):
                image, box = transform(image, box)
                self.assertEqual(tuple(box), visible_edges(image))
            self.assertEqual(image.tobytes(), self.image.tobytes())
            self.assertEqual(box, self.box)

    def test_affine_and_clipping(self):
        for args in [(0, 1, -45, 10), (12, 0.91, 6, 15), (-8, 1.1, 30, 7)]:
            image, box = _warp(self.image, self.box, *args)
            self.assertIsNot(image, self.image)
            for observed, expected in zip(visible_edges(image), box):
                self.assertAlmostEqual(observed, expected, delta=1.5)
        original, box = _warp(self.image, self.box, 0, 1, 300, 0)
        self.assertIs(original, self.image)
        self.assertEqual(box, self.box)

    def test_seeded_augmentation(self):
        def sample():
            random.seed(42)
            torch.manual_seed(42)
            return augment(self.image, self.box)
        a, b = sample()
        c, d = sample()
        self.assertEqual(a.tobytes(), c.tobytes())
        self.assertEqual(b, d)
        self.assertNotEqual(a.tobytes(), self.image.tobytes())


class DatasetTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / "images").mkdir()
        ann = ["filename,label,xmin,ymin,xmax,ymax"]
        parts = ["filename,split"]
        for i, split in enumerate(("train", "val", "test")):
            name = f"item{i}.jpg"
            ann.append(f"{name},Pen,0,0,640,480")
            parts.append(f"{name},{split}")
            mask((640, 480), [0, 0, 640, 480]).save(self.root / "images" / name)
        (self.root / "annotations.csv").write_text("\n".join(ann))
        (self.root / "splits.csv").write_text("\n".join(parts))

    def test_output_format_normalization_and_split_guards(self):
        for part in ("train", "val", "test"):
            ds = OfficeDataset(part, mean=[.5]*3, std=[.25]*3, root=self.root)
            self.assertEqual(len(ds), 1)
            rgb, label, target = ds[0]
            self.assertEqual(tuple(rgb.shape), (3, 320, 320))
            self.assertEqual(CLASSES[label], "Pen")
            torch.testing.assert_close(target, torch.tensor([.5, .5, 1., .75]))
            torch.testing.assert_close(rgb[:, 160, 160], torch.full((3,), 2.0))
            if part != "train":
                with self.assertRaises(ValueError):
                    OfficeDataset(part, augment=True, root=self.root)
        with self.assertRaises(ValueError):
            OfficeDataset("train", std=(0, 1, 1), root=self.root)

    def test_invalid_metadata(self):
        path = self.root / "annotations.csv"
        original = path.read_text()
        path.write_text(original.replace("640,480", "641,480"))
        with self.assertRaisesRegex(ValueError, "Invalid box"):
            OfficeDataset("train", root=self.root)[0]
        path.write_text(original + "\n" + original.splitlines()[1])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            OfficeDataset("train", root=self.root)
        path.write_text(original.replace("item1.jpg", "missing.jpg"))
        with self.assertRaisesRegex(ValueError, "different photos"):
            OfficeDataset("train", root=self.root)


if __name__ == "__main__":
    unittest.main()
