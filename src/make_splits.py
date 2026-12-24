"""Build reproducible scene-level splits for the 124-photo office dataset.

Run python src/make_splits.py from the folder containing data/.
The inputs are annotations.csv and scenes.csv. No photos or labels are edited.
"""
import csv
from collections import Counter, defaultdict
from io import StringIO
from pathlib import Path
from random import Random

CLASSES = ("Stapler", "Pen", "Pencil", "Glasses")
SPLITS = ("train", "val", "test")
# Reserve the desk for final testing. The tile setup is used for training.
PERSONAL = {"S01": "test", "S02": "train", "hand": "train", "kitchen": "val", "sofa": "train"}
SEED = 42


def index_csv(text, fields):
    reader = csv.DictReader(StringIO(text.lstrip("\ufeff")))
    if reader.fieldnames != fields.split(","):
        raise ValueError(f"Expected the CSV header {fields}")
    by_name = {}
    for row in reader:
        name = row["filename"]
        if not name or name in by_name or None in row or not all(row.values()):
            raise ValueError(f"Missing value, extra column or duplicate filename near {name!r}")
        by_name[name] = row
    return by_name


def csv_string(header, records):
    out = StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(records)
    return out.getvalue()


def make_splits(annotations, scenes):
    labels = index_csv(annotations, "filename,label,xmin,ymin,xmax,ymax")
    groups = index_csv(scenes, "filename,scene")
    if labels.keys() != groups.keys() or len(labels) != 124:
        raise ValueError("Expected the same 124 filenames in both input files.")

    by_scene = defaultdict(list)
    for name, row in labels.items():
        group = groups[name]["scene"]
        if row["label"] not in CLASSES:
            raise ValueError(f"Unknown label for {name}")
        if name.startswith("public_") != (group not in PERSONAL):
            raise ValueError(f"Check the scene ID for {name}")
        by_scene[group].append(name)

    # Each personal background contributes one group. A group can
    # never cross the split boundary because we assign the entire scene.
    per_class = dict(S01=5,S02=5,hand=8,kitchen=4,sofa=6)
    for group in PERSONAL:
        expected = Counter({label: per_class[group] for label in CLASSES})
        if Counter(labels[f]["label"] for f in by_scene[group]) != expected:
            raise ValueError(f"Expected {per_class[group]} photos per class in {group}.")

    # Each public photo has its own source scene. Pick one per class for
    # validation. Use the other two per class to give training more variety.
    public = defaultdict(list)
    for group, names in by_scene.items():
        if group in PERSONAL:
            continue
        if len(names) != 1:
            raise ValueError(f"Public scene {group} needs a new group allocation.")
        public[labels[names[0]]["label"]].append(group)

    random = Random(SEED)
    assignment = dict(PERSONAL)
    for label in CLASSES:
        candidates = sorted(public[label])
        if len(candidates) != 3:
            raise ValueError(f"Expected three public photos of class {label}.")
        validation = random.choice(candidates)
        for group in candidates:
            assignment[group] = "val" if group == validation else "train"

    split = {name: assignment[groups[name]["scene"]] for name in sorted(labels)}
    counts = Counter((labels[name]["label"], part) for name, part in split.items())
    table = []
    for label in CLASSES:
        sizes = [counts[label, part] for part in SPLITS]
        if sizes != [21, 5, 5]:
            raise ValueError(f"Unexpected split counts for {label}: {sizes}")
        table.append([label, *sizes, sum(sizes)])
    table.append(["Total", *(sum(row[i] for row in table) for i in range(1, 5))])
    return (csv_string(["filename", "split"], split.items()),
            csv_string(["label", *SPLITS, "total"], table))


def main():
    data = Path("data")
    splits, counts = make_splits(
        (data / "annotations.csv").read_text(encoding="utf-8-sig"),
        (data / "scenes.csv").read_text(encoding="utf-8-sig"),
    )
    Path("reports").mkdir(exist_ok=True)
    (data / "splits.csv").write_bytes(splits.encode())
    Path("reports/split_counts.csv").write_bytes(counts.encode())
    print(counts, end="")
    print("Saved data/splits.csv and reports/split_counts.csv")


if __name__ == "__main__":
    main()
