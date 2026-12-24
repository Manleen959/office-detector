"""CPU prediction for a directory of single-object photographs."""
import argparse
import csv
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torchvision.transforms import functional as TF

from src.dataset import CLASSES, SIZE, _layout, letterbox
from src.model import OfficeNet

DEFAULT = Path(__file__).resolve().parent / "checkpoints" / "best.pt"
HEADER = ("filename", "label", "xmin", "ymin", "xmax", "ymax")


def restore(box, width, height):
    """Undo the actual rounded resize and padding. Max coordinates are exclusive."""
    w, h, _, left, top = _layout(width, height, SIZE)
    x, y, bw, bh = box

    def axis(center, span, pad, resized, original):
        def edge(position):
            return round((position * SIZE - pad) * original / resized)
        low = max(0, min(original - 1, edge(center - span / 2)))
        high = max(low + 1, min(original, edge(center + span / 2)))
        return low, high

    x1, x2 = axis(x, bw, left, w, width)
    y1, y2 = axis(y, bh, top, h, height)
    return x1, y1, x2, y2


class Predictor:
    def __init__(self, path=DEFAULT):
        torch.set_num_threads(min(2, torch.get_num_threads()))
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if tuple(ck["classes"]) != CLASSES:
            raise ValueError("Class order differs from this checkpoint.")
        self.model = OfficeNet()
        self.model.load_state_dict(ck["model"])
        self.model.eval()
        self.stats = ck["mean"], ck["std"]

    @torch.inference_mode()
    def __call__(self, path):
        with Image.open(path) as raw:
            image = ImageOps.exif_transpose(raw).convert("RGB")
        padded = letterbox(image)[0]
        x = TF.normalize(TF.to_tensor(padded), *self.stats)
        scores, boxes = self.model(x.unsqueeze(0))
        return CLASSES[scores[0].argmax().item()], restore(boxes[0].tolist(), *image.size)


def run(input_dir, output, checkpoint=DEFAULT):
    predictor = Predictor(checkpoint)
    paths = sorted(p for p in Path(input_dir).iterdir() if p.is_file()
                   and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    rows = []
    for path in paths:
        label, box = predictor(path)
        rows.append((path.name, label, *box))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(HEADER)
        writer.writerows(rows)
    print(f"Wrote {len(rows)} predictions to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--checkpoint", default=DEFAULT, type=Path)
    run(**vars(parser.parse_args()))
