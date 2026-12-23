"""Resize original photos to a 640-pixel long edge using the Step 4 settings.

From the project folder, run python src/resize.py raw_photos data/images.
Use a new destination when you already have labelled images. This script
leaves the originals and any existing destination photos untouched.
"""
import argparse
from pathlib import Path

from PIL import Image, ImageOps

LONG_EDGE = 640
EXTENSIONS = {".jpeg", ".jpg", ".png"}


def resize_photo(source, destination):
    """Correct orientation, preserve proportions and save an RGB JPEG."""
    with Image.open(source) as photo:
        upright = ImageOps.exif_transpose(photo).convert("RGB")
    width, height = upright.size
    if max(width, height) < LONG_EDGE:
        raise ValueError(f"{source.name} is too small. Use a larger original.")
    scale = LONG_EDGE / max(width, height)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    resized = upright.resize(size, Image.Resampling.LANCZOS)
    resized.info.clear()
    with destination.open("xb") as stream:
        resized.save(stream, format="JPEG", quality=92)


def resize_folder(raw, output):
    if not raw.is_dir():
        raise ValueError(f"Missing input folder {raw}")
    if raw.resolve() == output.resolve():
        raise ValueError("Choose separate input and output folders.")
    photos = sorted(p for p in raw.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not photos:
        raise ValueError("No JPEG or PNG photos found.")
    # Check all names first. Two source extensions can yield the same .jpg.
    taken = {p.name.casefold() for p in output.iterdir()} if output.exists() else set()
    jobs = []
    for source in photos:
        target = output / (source.stem + ".jpg")
        if target.name.casefold() in taken:
            raise ValueError(f"Duplicate or existing output {target.name}. Use a fresh folder and unique names.")
        taken.add(target.name.casefold())
        jobs.append((source, target))
    output.mkdir(parents=True, exist_ok=True)
    for source, target in jobs:
        resize_photo(source, target)
    print(f"Saved {len(jobs)} JPEGs in {output} with a {LONG_EDGE}-pixel long edge.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path, help="Folder of original photos")
    parser.add_argument("output", type=Path, help="Folder for resized copies")
    args = parser.parse_args()
    try:
        resize_folder(args.raw, args.output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
