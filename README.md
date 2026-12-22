# Office Object Detection

The goal is to train a small PyTorch model from scratch. Given a photo of one object, it will predict **Stapler**, **Pen**, **Pencil** or **Glasses** and return the four edges of a box around the object in the original photo's pixels.

## 1 · Check the setup

The setup notebook runs without photos. It checks Python, the eight libraries, a CPU calculation and any GPU that Colab assigns.

1. Open [01_setup.ipynb](notebooks/01_setup.ipynb) on GitHub and click **Download raw file**.
2. Open [Google Colab](https://colab.research.google.com/) and select **Upload notebook**. Choose the downloaded file.
3. Under **Runtime → Change runtime type**, choose **T4 GPU** if available, then **Save**. CPU is enough to check the setup.
4. Choose **Runtime → Run all**. Look for **Setup checks passed**. The first cell shows the actual device. Only a GPU name containing T4 confirms a T4 assignment.

Use Colab's preinstalled GPU libraries. Installing this repository's CPU packages in Colab would switch PyTorch to CPU. You can disconnect the runtime after the check. No GPU time is needed while taking photos.

## 2 · Take the first four photos

Follow the [first photo session](PHOTO_GUIDE.md). Start with one photo each of a stapler, pen, pencil and pair of glasses on the same desk, with only one target object in each frame. Keep the originals on your device. The [offline checklist](tools/photo-checklist/index.html) can track saved photos and export the scene log.

## Project files

| File or folder | What it holds |
| --- | --- |
| `data/images/` | Working copies of photos after resizing. Originals stay separate. |
| [annotations.csv](data/annotations.csv) | The image name, object label and box edges in pixels, one row per labelled photo. |
| [scenes.csv](data/scenes.csv) | The scene ID for each saved photo. Photos from the same setup stay together. |
| [splits.csv](data/splits.csv) | The use of each photo. Training teaches the model, validation guides changes and testing measures the final result. |
| `src/` | Python source files, starting with an empty package. |
| `notebooks/` | Notebooks that run in the browser. |
| `checkpoints/` | Model weights saved during training. |
| [predict.py](predict.py) | A placeholder for CPU prediction. No model has been trained. |
| [SOURCES.md](SOURCES.md) and [REPORT.md](REPORT.md) | Image credits and the project report. |

## Reproduce the CPU setup

For a separate Linux machine, the tested environment uses Python 3.12 and the eight package versions in [requirements.txt](requirements.txt). The following commands run from the repository root. Colab users can skip them.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
```

## Project rules

- Use real photographs and human annotations. Credit every external dataset and verify its licence.
- Train from scratch with fewer than 2,000,000 trainable parameters. Use torchvision only for transforms and scikit-learn only for the confusion matrix.
- Exclude pretrained weights, model libraries such as timm and torchvision.models, YOLO, Lightning and fastai.
- Keep original photos, credentials and training runs out of GitHub uploads. The Git ignore file protects local Git operations only.
- Confirm the annotation and source formats against sections 3.2 and 3.5 of the full assignment before labelling or importing public data.
