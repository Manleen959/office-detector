"""Step 9. Run python -m src.checks with the Step 6 data folder in the project root."""
import csv
import json
import random
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import patheffects
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, PercentFormatter
from PIL import Image

from .check_labels import check
from .dataset import CLASSES, OfficeDataset, SIZE, letterbox_pair

INK = "#143438"
TEAL = "#00695c"
PAPER = "#f5f8f6"
PARTS = ("train", "val", "test")


def read_image(root, name):
    with Image.open(root / "images" / name) as im:
        return im.convert("RGB")


def training_stats(root):
    """Pixel-weighted RGB population moments on original Step 6 training JPEGs."""
    train = OfficeDataset("train", root=root)
    # 256 bins per channel are enough for 8-bit pixels. Never count padding.
    hist = np.zeros((3, 256), dtype=np.int64)
    for row in train.rows:
        image = read_image(train.root, row["filename"])
        hist += np.asarray(image.histogram(), dtype=np.int64).reshape(3, 256)
    pixel_count = int(hist[0].sum())
    values = np.arange(256, dtype=np.float64) / 255.0
    mean = (hist @ values) / pixel_count
    variance = (hist * (values - mean[:, None]) ** 2).sum(axis=1) / pixel_count
    std = np.sqrt(variance)
    if not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError("Check the training images for a constant RGB channel.")
    return {"mean": mean.tolist(), "std": std.tolist()}, pixel_count


def counts_table(datasets, destination):
    counts = {part: Counter(r["label"] for r in ds.rows) for part, ds in datasets.items()}
    table = [["Class", "Train", "Validation", "Test", "Total"]]
    for label in CLASSES:
        line = [counts[s][label] for s in PARTS]
        table.append([label, *line, sum(line)])
    table.append(["Total", *(sum(col) for col in list(zip(*table[1:]))[1:])])
    with destination.open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream, lineterminator="\n").writerows(table)
    for row in table:
        print("{:<11} {:>6} {:>12} {:>6} {:>7}".format(*row))


def coordinates(row):
    return [int(row[k]) for k in ("xmin", "ymin", "xmax", "ymax")]


def draw_box(ax, rgb, box):
    left, top, right, bottom = box
    ax.imshow(rgb, extent=(0, SIZE, SIZE, 0))
    line = Rectangle((left, top), right-left, bottom-top, fill=False, lw=1.5, ec="#c4ff46")
    line.set_path_effects([patheffects.Stroke(linewidth=2.8, foreground="#14231e"),
                           patheffects.Normal()])
    ax.add_patch(line)
    ax.set(xlim=(0, SIZE), ylim=(SIZE, 0))
    ax.axis("off")


def save_grid(fig, axes, columns, rows, path):
    for ax, name in zip(axes[0], columns):
        ax.set_title(name, fontsize=12, color=INK, weight="bold", pad=9)
    for ax, name in zip(axes[:, 0], rows):
        ax.text(-.06, .5, name, color=TEAL, weight="bold", ha="right",
                va="center", fontsize=12, transform=ax.transAxes)
    fig.savefig(path, dpi=130, bbox_inches="tight", pad_inches=.21)
    plt.close(fig)


def sample_grid(datasets, output):
    """Visual audit only. Held-out examples never enter the RGB calculation."""
    rng = random.Random(42)
    fig, axes = plt.subplots(4, 5, figsize=(12.5, 10), facecolor=PAPER)
    fig.subplots_adjust(left=.09, right=.99, bottom=.01, top=.93, wspace=.04, hspace=.04)
    for i, label in enumerate(CLASSES):
        selected = []
        for part, number in zip(PARTS, (3, 1, 1)):
            choices = [r for r in datasets[part].rows if r["label"] == label]
            selected.extend((datasets[part].root, r) for r in rng.sample(choices, number))
        for ax, (root, r) in zip(axes[i], selected):
            image = read_image(root, r["filename"])
            canvas, box = letterbox_pair(image, coordinates(r))
            draw_box(ax, canvas, box)
    save_grid(fig, axes, ["Training 1", "Training 2", "Training 3", "Validation", "Test"],
              CLASSES, output / "samples.png")


def box_histogram(datasets, output):
    percentages = []
    for ds in datasets.values():
        for row in ds.rows:
            with Image.open(ds.root / "images" / row["filename"]) as image:
                width, height = image.size
            left, top, right, bottom = coordinates(row)
            percentages.append(100 * (right-left) * (bottom-top) / (width * height))
    median = float(np.median(percentages))
    fig, ax = plt.subplots(figsize=(10, 4.7), facecolor=PAPER)
    fig.subplots_adjust(left=.083, right=.968, bottom=.17, top=.75)
    fig.text(.045, .885, "How much of each photo does the box cover?", fontsize=17,
             color=INK, weight="bold")
    fig.text(.045, .807, f"{len(percentages)} photos    /    Median {median:.1f}%    /    "
             f"Range {min(percentages):.1f}% to {max(percentages):.1f}%", color=TEAL, fontsize=11)
    ax.set_facecolor(PAPER)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce5e3")
    heights, edges, _ = ax.hist(percentages, bins=np.arange(0, 101, 5), rwidth=.87, color=TEAL)
    for n, x in zip(heights, edges[:-1]):
        if n:
            ax.text(x+2.5, n+.25, str(int(n)), ha="center", color=INK, fontsize=9)
    ax.set(xlim=(0, 100), ylim=(0, max(heights)*1.18), xticks=np.arange(0, 101, 10))
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax.set_xlabel("Box area as a percentage of the original photo area", color=INK, labelpad=9)
    ax.set_ylabel("Photos", color=INK, labelpad=8)
    ax.tick_params(axis="both", length=0, colors=INK, pad=6)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.savefig(output / "box_sizes.png", dpi=130)
    plt.close(fig)
    print(f"Median box area across all photos: {median:.1f}%.")


def augmentation_grid(train, output):
    """Compare the same training indices using the actual Step 8 targets."""
    augmented = OfficeDataset("train", root=train.root, augment=True)
    examples = ("stapler_007.jpg", "pen_008.jpg", "pencil_009.jpg", "glasses_008.jpg")
    indices = {row["filename"]: i for i, row in enumerate(train.rows)}
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.3), facecolor=PAPER)
    fig.subplots_adjust(left=.09, right=.99, bottom=.01, top=.92, wspace=.035, hspace=.05)
    state = random.getstate()
    try:
        with torch.random.fork_rng(devices=[]):
            random.seed(42)
            torch.random.default_generator.manual_seed(42)
            for col, name in enumerate(examples):
                for row, ds in enumerate((train, augmented)):
                    image, label, target = ds[indices[name]]
                    cx, cy, w, h = (target * SIZE).tolist()
                    box = [cx-w/2, cy-h/2, cx+w/2, cy+h/2]
                    if label != col or not (0 < w <= SIZE and 0 < h <= SIZE
                            and min(box) >= -1e-4 and max(box) <= SIZE+1e-4):
                        raise ValueError(f"Check the transformed box for {name}")
                    draw_box(axes[row, col], image.permute(1, 2, 0).numpy(), box)
    finally:
        random.setstate(state)
    save_grid(fig, axes, CLASSES, ("Before", "After"), output / "augmentation.png")


def run_checks(root="data", output="outputs", stats_path="src/stats.json"):
    root, output, stats_path = Path(root), Path(output), Path(stats_path)
    if not (root / "splits.csv").is_file():
        raise ValueError("Use the data folder from office-photos-split.zip.")
    check(root)
    datasets = {part: OfficeDataset(part, root=root) for part in PARTS}
    output.mkdir(exist_ok=True, parents=True)
    counts_table(datasets, output / "split_counts.csv")
    stats, n = training_stats(root)
    print(f"RGB statistics from {len(datasets['train'])} training photos ({n:,} pixels).")
    for key in ("mean", "std"):
        print(f"{key:5s}", "  ".join(f"{v:.6f}" for v in stats[key]))
    sample_grid(datasets, output)
    box_histogram(datasets, output)
    augmentation_grid(datasets["train"], output)

    # Test the downstream interface before exporting the two RGB vectors.
    normalized = OfficeDataset("train", root=root, **stats)
    if not all(torch.isfinite(image).all().item() for image, _, _ in normalized):
        raise ValueError("Non-finite values in normalized training data.")
    stats_path.parent.mkdir(exist_ok=True, parents=True)
    stats_path.write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Step 9 passed. Saved the figures, counts and stats.json.")
    return stats


if __name__ == "__main__":
    run_checks()
