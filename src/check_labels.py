"""Check the office dataset without changing photographs, boxes or splits.

Run python src/check_labels.py office-photos-split.zip from the project folder.
For extracted files run python src/check_labels.py data. The only files
read from a ZIP are CSV tables and images. No uploaded code is run.
"""
import argparse
import hashlib
import re
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from PIL import Image

if __package__:
    from .make_splits import CLASSES, SPLITS, index_csv, make_splits
else:
    from make_splits import CLASSES, SPLITS, index_csv, make_splits


def check_dataset(names, read):
    required = {"annotations.csv", "scenes.csv"}
    if not required <= names:
        raise ValueError("Choose the Step 5 or Step 6 ZIP, or its extracted data folder.")
    annotations = read("annotations.csv").decode("utf-8-sig")
    scenes = read("scenes.csv").decode("utf-8-sig")
    rows = index_csv(annotations, "filename,label,xmin,ymin,xmax,ymax")
    groups = index_csv(scenes, "filename,scene")
    image_files = {n for n in names if n.startswith("images/") and n != "images/.gitkeep"}
    if image_files != {"images/" + name for name in rows} or rows.keys() != groups.keys():
        raise ValueError("Match the filenames in images, annotations.csv and scenes.csv one to one.")

    counts = Counter()
    seen = {}
    for name, row in rows.items():
        if not re.fullmatch(r"(?:public_)?(?:stapler|pen|pencil|glasses)_[0-9]{3}\.jpg", name):
            raise ValueError(f"Unexpected image name {name!r}")
        label = row["label"]
        if label not in CLASSES or label.lower() != name.removeprefix("public_").split("_")[0]:
            raise ValueError(f"Check the class for {name}")
        with Image.open(BytesIO(read("images/" + name))) as im:
            w, h = im.size
            if im.format != "JPEG" or im.mode != "RGB" or max(w, h) != 640:
                raise ValueError(f"Expected an RGB JPEG with a 640-pixel long edge for {name}")
            digest = hashlib.sha256(im.tobytes()).digest()
        if digest in seen:
            raise ValueError(f"{name} duplicates {seen[digest]}")
        seen[digest] = name

        coords = [row[k] for k in ("xmin", "ymin", "xmax", "ymax")]
        if not all(c.isascii() and c.isdecimal() for c in coords):
            raise ValueError(f"Expected whole pixel coordinates for {name}")
        left, top, right, bottom = map(int, coords)
        if not (0 <= left < right <= w and 0 <= top < bottom <= h):
            raise ValueError(f"Check the bounding box for {name}")
        # Use the longer box dimension so thin pens and pencils still qualify.
        if max(right - left, bottom - top) < 0.05 * max(w, h):
            raise ValueError(f"The object in {name} spans less than 5% of the image long edge.")
        counts[label] += 1

    if counts != Counter({label: 13 for label in CLASSES}):
        raise ValueError("Expected 13 photographs of each of the four objects.")
    print(f"Verified {len(rows)} distinct photos and {len(rows)} bounding boxes.")
    print(" | ".join(f"{label} {counts[label]}" for label in CLASSES))
    if "splits.csv" not in names:
        print("No splits.csv supplied. Checked labels only.")
        return

    parts = index_csv(read("splits.csv").decode("utf-8-sig"), "filename,split")
    if parts.keys() != rows.keys():
        raise ValueError("The split file must list every photo once.")
    scene_sets = defaultdict(set)
    for name, part in parts.items():
        if part["split"] not in SPLITS:
            raise ValueError(f"Invalid split for {name}")
        scene_sets[groups[name]["scene"]].add(part["split"])
    if any(len(sets) > 1 for sets in scene_sets.values()):
        raise ValueError("A scene appears in more than one split.")
    expected, _ = make_splits(annotations, scenes)
    if parts != index_csv(expected, "filename,split"):
        raise ValueError("The split differs from the saved Step 6 method with seed 42.")
    totals = Counter(part["split"] for part in parts.values())
    print(" | ".join(f"{part} {totals[part]}" for part in SPLITS))
    print(f"Step 7 checks passed. All {len(scene_sets)} scenes stay within one split each.")


def check(path):
    if path.is_dir():
        data = path / "data" if (path / "data").is_dir() else path
        names = {p.relative_to(data).as_posix() for p in data.rglob("*") if p.is_file()}
        check_dataset(names, lambda name: (data / name).read_bytes())
        return
    with ZipFile(path) as archive:
        entries = archive.infolist()
        if sum(e.file_size for e in entries) > 50_000_000:
            raise ValueError("Please select the small resized dataset ZIP.")
        if len(entries) != len(set(archive.namelist())):
            raise ValueError("The ZIP contains a repeated filename.")
        names = {e.filename[5:] for e in entries if e.filename.startswith("data/") and not e.is_dir()}
        check_dataset(names, lambda name: archive.read("data/" + name))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", default=Path("data"))
    try:
        check(parser.parse_args().source)
    except (ValueError, OSError, BadZipFile) as exc:
        parser.error(str(exc))
