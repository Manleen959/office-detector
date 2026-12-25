"""Train OfficeNet on the scene split. Only training and validation are used."""
import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from .dataset import CLASSES, OfficeDataset
from .model import OfficeNet, PARAMETER_LIMIT, trainable_parameters

SEED = 42
BATCH_SIZE = 8
MAX_LR = 0.001
WEIGHT_DECAY = 0.05


def seed_all(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def to_xyxy(box):
    """Convert normalized center/size targets to left, top, right, bottom."""
    center, size = box.chunk(2, dim=-1)
    return torch.cat((center - size / 2, center + size / 2), dim=-1)


def iou_giou(pred, target):
    """Paired IoU and generalized IoU for corner-coordinate boxes."""
    def area(lo, hi):
        return (hi - lo).clamp_min(0).prod(dim=-1)

    p0, p1 = pred.chunk(2, dim=-1)
    t0, t1 = target.chunk(2, dim=-1)
    inter = area(torch.maximum(p0, t0), torch.minimum(p1, t1))
    union = area(p0, p1) + area(t0, t1) - inter
    hull = area(torch.minimum(p0, t0), torch.maximum(p1, t1))
    iou = inter / union.clamp_min(1e-7)
    return iou, iou - (hull - union).clamp_min(0) / hull.clamp_min(1e-7)


def detection_loss(logits, boxes, labels, targets):
    iou, giou = iou_giou(to_xyxy(boxes), to_xyxy(targets))
    classification = F.cross_entropy(logits, labels, label_smoothing=0.05)
    coordinates = F.smooth_l1_loss(boxes, targets, beta=0.1)
    # Scale the size error relative to the true span for thin objects.
    relative = F.smooth_l1_loss(boxes[:,2:].clamp_min(.001).log(),
                                targets[:,2:].log(), beta=.3)
    loss = classification + .4 * relative + 5 * coordinates + 2 * (1 - giou).mean()
    return loss, iou


def make_loader(ds, shuffle, batch_size=BATCH_SIZE):

    generator = torch.Generator().manual_seed(SEED)
    if shuffle and isinstance(ds, OfficeDataset):
        from collections import Counter
        counts = Counter(r["label"] for r in ds.rows)
        weights = [1/counts[r["label"]] for r in ds.rows]
        sampler = torch.utils.data.WeightedRandomSampler(weights, 192, generator=generator)
        return DataLoader(ds, batch_size=batch_size, sampler=sampler, generator=generator)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0,
                      generator=generator, drop_last=False)


def run_epoch(model, loader, device, opt=None, sched=None):
    """Return the sample-weighted loss, classification accuracy and mean IoU."""
    training = opt is not None
    model.train() if training else model.eval()
    seen, correct, loss_sum, iou_sum = 0, 0, 0.0, 0.0
    with (torch.enable_grad() if training else torch.no_grad()):
        for images, labels, targets in loader:
            images = images.to(device, memory_format=torch.channels_last)
            labels, targets = labels.to(device), targets.to(device)
            if training:
                opt.zero_grad(set_to_none=True)
            logits, boxes = model(images)
            loss, iou = detection_loss(logits, boxes, labels, targets)
            if not torch.isfinite(loss).item():
                raise FloatingPointError("A non-finite loss stopped this run.")
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                opt.step()
                if sched is not None:
                    sched.step()
            seen += len(labels)
            loss_sum += loss.item() * len(labels)
            correct += (logits.argmax(1) == labels).sum().item()
            iou_sum += iou.detach().sum().item()
    if not seen or seen != len(loader.sampler):
        raise RuntimeError("The epoch must include every sampled index.")
    return loss_sum / seen, correct / seen, iou_sum / seen


def new_run(device, epochs, batches):
    """Use the same initialization and optimizer for each independent run."""
    seed_all()
    model = OfficeNet().to(device, memory_format=torch.channels_last)
    if trainable_parameters(model) >= PARAMETER_LIMIT:
        raise ValueError("Too many trainable parameters.")
    optimizer = torch.optim.AdamW(model.parameters(), lr=MAX_LR, weight_decay=WEIGHT_DECAY)
    steps = epochs * batches
    if steps <= 0:
        raise ValueError("The number of training steps must be positive.")
    # Keep at least two warm-up steps even for the two-epoch smoke test.
    scheduler = None
    if steps >= 4:
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=MAX_LR, total_steps=steps, pct_start=max(.05, 2 / steps)
        )
    return model, optimizer, scheduler


def save_table(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def smoke_test(root, stats, device):
    """Run two complete training epochs and discard this model."""
    train = make_loader(OfficeDataset("train", root=root, augment=True, **stats), True)
    val = make_loader(OfficeDataset("val", root=root, **stats), False)
    model, opt, sched = new_run(device, 2, len(train))
    first = next(model.parameters()).detach().clone()
    for epoch in (1, 2):
        tr = run_epoch(model, train, device, opt, sched)
        va = run_epoch(model, val, device)
        print(f"Check {epoch}/2   training loss {tr[0]:.3f}   validation loss {va[0]:.3f}", flush=True)
    if torch.equal(first, next(model.parameters()).detach()):
        raise RuntimeError("The optimizer did not update the model.")
    print(f"Training check passed. {len(train.sampler)} draws in {len(train)} batches per epoch.")
    return {"epochs": 2, "batches_per_epoch": len(train), "photos_per_epoch": len(train.dataset)}


def fit_check(root, stats, device, out, epochs=80):
    """Try to memorize four training examples per class. No validation or test photos."""
    data = OfficeDataset("train", root=root, augment=False, **stats)
    rng = random.Random(SEED)
    indices = []
    for label in CLASSES:
        pool = [i for i, row in enumerate(data.rows) if row["label"] == label]
        indices.extend(rng.sample(pool, 4))
    small = Subset(data, indices)
    train, evaluate = make_loader(small, True), make_loader(small, False)
    model, opt, sched = new_run(device, epochs, len(train))
    history = []
    for epoch in range(epochs + 1):
        if epoch:
            run_epoch(model, train, device, opt, sched)
        if epoch % 5 == 0 or epoch == epochs:
            loss, acc, iou = run_epoch(model, evaluate, device)
            history.append(dict(epoch=epoch, loss=loss, accuracy=acc, mean_iou=iou))
            print(f"16-photo check {epoch:3d}   accuracy {acc:.1%}   mean IoU {iou:.3f}", flush=True)
            if acc == 1 and iou >= .75:
                break
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    save_table(out / "fit_check.csv", history)
    return {"examples": len(small), "start": history[0], "end": history[-1]}


def validate_checkpoint(path, validation, device="cpu"):
    """Reload a saved model and measure it on the same validation examples."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = OfficeNet()
    model.load_state_dict(checkpoint["model"], strict=True)
    model = model.to(device, memory_format=torch.channels_last)
    loss, acc, iou = run_epoch(model, validation, device)
    expected = checkpoint["metrics"]
    measured = dict(val_loss=loss, val_acc=acc, val_iou=iou)
    if any(not math.isclose(expected[k], v, abs_tol=1e-4, rel_tol=1e-4)
           for k, v in measured.items()):
        raise RuntimeError("The reloaded weights did not reproduce validation metrics.")
    return measured


def train_run(root, stats, device, out, augmentation=True, epochs=24, patience=7):
    """Start from independent random weights. Save the epoch with lowest validation loss."""
    if epochs < 1 or patience < 1:
        raise ValueError("Choose positive epoch and patience limits.")
    name = "augmented" if augmentation else "noaug"
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    train = make_loader(OfficeDataset("train", root=root, augment=augmentation, **stats), True)
    val = make_loader(OfficeDataset("val", root=root, augment=False, **stats), False)
    model, opt, sched = new_run(device, epochs, len(train))
    num_params = trainable_parameters(model)
    print(f"{name}   {num_params:,} parameters   {len(train.dataset)} train   "
          f"{len(val.dataset)} validation   {len(train)} batches", flush=True)
    filename = out / f"{name}.pt"
    start = time.monotonic()
    history = []
    best = None
    for epoch in range(1, epochs + 1):
        lr = opt.param_groups[0]["lr"]
        tr = run_epoch(model, train, device, opt, sched)
        va = run_epoch(model, val, device)
        row = dict(epoch=epoch, train_loss=tr[0], train_acc=tr[1], train_iou=tr[2],
                   val_loss=va[0], val_acc=va[1], val_iou=va[2], learning_rate=lr)
        history.append(row)
        if best is None or va[0] < best["val_loss"]:
            best = row
            checkpoint = dict(model=model.state_dict(), **stats, metrics=best,
                              architecture="OfficeNet", classes=list(CLASSES),
                              seed=SEED, augmentation=augmentation, epoch=epoch)
            temp = filename.with_suffix(".tmp")
            torch.save(checkpoint, temp)
            temp.replace(filename)
        save_table(out / f"{name}_history.csv", history)
        stopping = epoch - best["epoch"] >= patience
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs or stopping:
            print(f"{name:9s}   {epoch:3d}/{epochs}   train loss {tr[0]:.3f}   "
                  f"val loss {va[0]:.3f}   val accuracy {va[1]:.0%}   "
                  f"val IoU {va[2]:.3f}   best epoch {best['epoch']}", flush=True)
        if stopping:
            print(f"Stopped after {patience} epochs without lower validation loss.")
            break

    validate_checkpoint(filename, val, device)
    elapsed = round(time.monotonic() - start, 2)
    print(f"Verified {filename.name} from epoch {best['epoch']} in {elapsed}s.", flush=True)
    return dict(run=name, checkpoint=filename.name, best=best, epochs_run=len(history),
                seconds=elapsed, train_count=len(train.dataset), val_count=len(val.dataset),
                parameters=num_params, seed=SEED, device=str(device), max_epochs=epochs,
                patience=patience, batch_size=BATCH_SIZE, max_lr=MAX_LR,
                weight_decay=WEIGHT_DECAY, torch_version=str(torch.__version__))


def plot_history(out, result):
    """Show the selected epoch alongside all recorded validation results."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import LogLocator, MaxNLocator, NullFormatter, PercentFormatter, StrMethodFormatter

    name = result["run"]
    with (out / f"{name}_history.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    x = [int(r["epoch"]) for r in rows]
    best = result["best"]
    title = "With augmentation" if name == "augmented" else "Without augmentation"
    ink, green, blue, paper = "#133439", "#067665", "#405cb0", "#f6f8f7"
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.35), facecolor=paper)
    fig.subplots_adjust(left=.057, right=.977, bottom=.185, top=.71, wspace=.29)
    fig.text(.035, .89, title, fontsize=17, color=ink, weight="bold")
    fig.text(.035, .79, f"Selected epoch {best['epoch']} of {x[-1]} by lowest validation loss",
             fontsize=11, color=ink)
    for pos, (ax, key, label) in enumerate(zip(
            axes, ("loss", "acc", "iou"), ("Loss", "Class accuracy", "Mean box IoU"))):
        ax.set_facecolor(paper)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#d6e3e0")
        ax.spines[:].set_visible(False)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.tick_params(length=0, colors=ink, labelsize=9)
        ax.set_xlabel("Epoch", color=ink)
        ax.axvline(best["epoch"], color="#839b96", ls=":", lw=1.1)
        for part, color in (("train", green), ("val", blue)):
            values = [float(r[f"{part}_{key}"]) for r in rows]
            ax.plot(x, values, color=color, lw=1.55, label="Training" if part == "train" else "Validation")
        ax.scatter([best["epoch"]], [best[f"val_{key}"]], color=blue, s=45,
                   edgecolors="white", zorder=4, clip_on=False)
        if pos:
            ax.set_ylim(-.02, 1.02)
            ax.set_yticks([0, .25, .5, .75, 1])
            if key == "acc":
                ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        else:
            losses = [float(r[f"{part}_loss"]) for r in rows for part in ("train", "val")]
            if max(losses) > 8 * min(losses) > 0:
                ax.set_yscale("log")
                ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
                ax.yaxis.set_minor_formatter(NullFormatter())
                ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
                ax.tick_params(which="minor", length=0)
                label = "Loss (log scale)"
        ax.set_title(label, color=ink, fontweight="bold", fontsize=11, pad=10)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", frameon=False,
               bbox_to_anchor=(.98, .96), ncol=2)
    fig.savefig(out / f"{name}_curves.png", dpi=140)
    plt.close(fig)


def compare_runs(out, runs, stats, smoke, fit):
    """Select by validation loss. """
    import shutil

    out = Path(out)
    if sorted(r["run"] for r in runs) != ["augmented", "noaug"]:
        raise ValueError("Need one independent run per augmentation setting.")
    selected = min(runs, key=lambda r: r["best"]["val_loss"])
    summary = []
    for result in runs:
        plot_history(out, result)
        b = result["best"]
        count = result["val_count"]
        summary.append(dict(run=result["run"], best_epoch=b["epoch"], epochs=result["epochs_run"],
                            val_loss=b["val_loss"], correct=round(b["val_acc"] * count),
                            validation_photos=count, val_acc=b["val_acc"], val_iou=b["val_iou"]))
    save_table(out / "comparison.csv", summary)
    shutil.copyfile(out / selected["checkpoint"], out / "best.pt")
    report = dict(selection="Lowest validation loss across both runs",
                  selected=selected["run"], checkpoint="best.pt", smoke=smoke,
                  fit_check=fit, runs=runs, test_evaluated=False)
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                      encoding="utf-8")
    (out / "stats.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n",
                                    encoding="utf-8")
    print("Validation results at each run's lowest loss")
    for line in summary:
        print(f"{line['run']:10s}   epoch {line['best_epoch']:3d}   loss {line['val_loss']:.3f}"
              f"   correct {line['correct']}/{line['validation_photos']}   mean IoU {line['val_iou']:.3f}")
    print(f"Selected {selected['run']} at epoch {selected['best']['epoch']} for best.pt.")
    print("The test set is still reserved.")
    return report


def export_results(out, destination):
    """Save only verified training artifacts. Photos and optimizer state stay out."""
    from zipfile import ZipFile, ZIP_DEFLATED

    out = Path(out)
    paths = ["best.pt", "comparison.csv", "summary.json", "fit_check.csv", "stats.json"]
    for name in ("augmented", "noaug"):
        paths.extend([name + suffix for suffix in (".pt", "_history.csv", "_curves.png")])
    with ZipFile(destination, "w", compression=ZIP_DEFLATED, compresslevel=2) as archive:
        for filename in paths:
            archive.write(out / filename, "checkpoints/" + filename)
    with ZipFile(destination) as archive:
        if archive.testzip() is not None or len(archive.namelist()) != len(paths):
            raise RuntimeError("The results ZIP did not pass verification.")
    print(f"Step 11 complete. Saved {Path(destination).name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data", type=Path)
    parser.add_argument("--stats", default=Path("src/stats.json"), type=Path)
    parser.add_argument("--out", default=Path("checkpoints"), type=Path)
    parser.add_argument("--epochs", type=int, default=24)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--no-aug", action="store_true", help="Train only the unaugmented baseline.")
    group.add_argument("--compare", action="store_true", help="Run both full experiments.")
    group.add_argument("--smoke", action="store_true", help="Try two epochs with disposable weights.")
    args = parser.parse_args()
    stats = json.loads(args.stats.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.smoke:
        smoke_test(args.root, stats, device)
        return
    if args.compare:
        smoke = None
        fit = None
        runs = [train_run(args.root, stats, device, args.out, flag, args.epochs)
                for flag in (True, False)]
        compare_runs(args.out, runs, stats, smoke, fit)

    else:
        result = train_run(args.root, stats, device, args.out, not args.no_aug, args.epochs)
        plot_history(args.out, result)


if __name__ == "__main__":
    main()
