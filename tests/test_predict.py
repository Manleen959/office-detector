import csv
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from predict import HEADER, restore, run
from src.dataset import SIZE, CLASSES, letterbox_pair
from src.model import OfficeNet


class PredictionTests(unittest.TestCase):
    def test_inverse(self):
        for w,h in [(3073,607),(473,1107),(357,640),(1,1)]:
            im = Image.new("RGB",(w,h))
            b = [w//6,h//7,w-w//3,h-h//4]
            _, (l,t,r,d) = letterbox_pair(im,b)
            norm = [(l+r)/2/SIZE,(t+d)/2/SIZE,(r-l)/SIZE,(d-t)/SIZE]
            self.assertEqual(restore(norm,w,h),tuple(b))

    def test_mixed_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            torch.save(dict(classes=CLASSES, model=OfficeNet().state_dict(),
                            mean=[.5]*3, std=[.2]*3), p/"test.pt")
            for name in ["1.JPG","2.jpeg","3.png"]:
                Image.new("L",(105,54)).save(p/name)
            run(p,p/"out.csv",p/"test.pt")
            with (p/"out.csv").open() as stream:
                head,*rows = list(csv.reader(stream))
            self.assertEqual(tuple(head),HEADER)
            self.assertEqual([r[0] for r in rows],["1.JPG","2.jpeg","3.png"])
            for row in rows:
                self.assertIn(row[1],CLASSES)
                l,t,r,d = map(int,row[2:])
                self.assertTrue(0 <= l < r <= 105 and 0 <= t < d <= 54)
