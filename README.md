# OfficeNet · one object per photograph

This branch contains a compact PyTorch CNN trained from random weights. Each photo should show one stapler, pen, pencil or pair of glasses. The model always predicts one label and one rectangle. It has no empty-scene or multiple-object mode.

This experiment includes 72 real stills taken from six owner-supplied recordings. The earlier guide advised against video frames. Confirm the acceptability of these stills and AI-assisted annotations with the evaluator before submitting. See [SOURCES.md](SOURCES.md) and [REPORT.md](REPORT.md). Earlier numbered notebooks and photo instructions describe a previous version and should be skipped for this build.

## Use Google Colab

Open OfficeNet-Colab.ipynb in Colab. Run the cells in order and choose the trusted OfficeNet-project.zip when prompted. That package includes the data, weights, scores and figures. The last cell accepts new photographs and downloads predictions.csv. Colab uses the runtime's installed libraries. For the pinned environment use the steps below.

## Run on CPU

Use Python 3.12 on Linux, with the project root as the current directory. The complete archive already contains data/images and the metadata files. When working from GitHub, extract office-data.zip at the repository root to populate data/ before training or scoring. The photo archive and all visual outputs are distributed separately from GitHub.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python predict.py --input_dir path/to/photos --output predictions.csv
```

The script reads .jpg, .jpeg and .png files in the supplied folder, ignoring case. Coordinates refer to the upright, EXIF-corrected original image. Top and left edges are inclusive. Bottom and right edges are exclusive. The bundled best.pt belongs to the 192-pixel version. The 320-pixel model from the earlier project uses different weights.

## Reproduce the experiment

Run in a fresh working copy to keep the supplied weights. Training replaces the files in checkpoints/. No raw recordings are needed. The training comparison on CPU used two threads, seed 42 and the file order in the supplied CSVs.

```sh
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MPLBACKEND=Agg
python -m src.make_splits
python -m src.checks
python -m src.model
python -m src.train --compare
python compare_views.py
python evaluate.py --split val
python evaluate.py --split test
```

The first two commands recreate the scene split, validate labels and save the training RGB statistics. The comparison includes a smoke test, a 16-photo fit check and two independent training runs. The checkpoint with lowest validation loss wins. The training summary describes the state before test evaluation. Evaluation creates outputs/test/metrics.json, predictions.csv, details.csv and examples.jpg. Scores can vary with hardware and library changes.

To verify the video-derived subset, optionally run `python -m src.extract path/to/six_clips` with the original filenames. It writes the 72 JPEGs into rebuilt/. The manifest specifies decoded frame indices and crop boundaries. The annotations already use resized image coordinates. Never split adjacent frames between training and testing.
