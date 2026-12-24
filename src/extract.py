"""Rebuild the 72 additional JPEGs using the crop manifest shipped with the dataset."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import cv2


def extract(folder, manifest, destination):
    destination.mkdir(exist_ok=True, parents=True)
    instructions = defaultdict(lambda: defaultdict(list))
    with manifest.open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            instructions[row["source"]][int(row["frame_index"])].append(row)
    for source, requests in instructions.items():
        cap = cv2.VideoCapture(str(folder / Path(source).name))
        try:
            for frame in range(max(requests)+1):
                if not cap.grab():
                    raise ValueError(f"Missing frame {frame} in {source}")
                if frame not in requests:
                    continue
                ok, pixels = cap.retrieve()
                if not ok:
                    raise ValueError(f"Cannot decode frame {frame}")
                for row in requests[frame]:
                    l,t,r,b = (int(row[name]) for name in ("x0","y0","x1","y1"))
                    crop = pixels[t:b,l:r]
                    scale = 640 / max(crop.shape[:2])
                    method = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
                    rgb = cv2.resize(crop,None,fx=scale,fy=scale,interpolation=method)
                    path = destination / Path(row["filename"]).name
                    if not cv2.imwrite(str(path),rgb,[cv2.IMWRITE_JPEG_QUALITY,94]):
                        raise OSError(path)
        finally:
            cap.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path("data/stills.csv"))
    parser.add_argument("--destination", type=Path, default=Path("rebuilt"))
    extract(**vars(parser.parse_args()))
