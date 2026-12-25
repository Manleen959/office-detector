# OfficeNet 320 • Single-object detection

The selected model classified 8 of 16 held-out photos correctly and detected 7 of 16 at IoU ≥ 0.50. Both pencils were classified as pens. This is a small classroom experiment. It does not establish an improvement over the old 192-pixel project, which used different images and splits.

## Data and checks

The starting pool changed because the original collection guide excludes video frames. The dataset consists of 40 manually labelled phone photos from two sessions, 389 Open Images photos and 19 LVIS photos with existing annotations. See [credits](SOURCES.md). The 40 personal examples include earlier evaluation images, so they stayed in training. Public candidates were screened using target counts, available licences, visual review and a perceptual duplicate filter. Each public source contributes at most one image. Supplied boxes guided variable-context crops. Coordinates were translated and scaled with the images to 640 pixels on the long side. This can bias the benchmark toward centered, larger objects. Small source crops can still look blurred. The original left edge of glasses_007 was retained at 5 pixels.

The formal problem statement allows this mixture. Public images are 91.1% of the total, above the earlier guide's suggested 40%. The optional desk-64 archive uses 37.5% public images and has no trained model attached. The main 448-photo split emphasizes retaining training examples while giving rare classes representation in both holdouts. Validation and test were sampled with seed 42 from public photos, restricting held-out Open Images examples to singleton source profiles and using Flickr IDs for LVIS. The split was frozen after quality filtering. Unknown session relationships cannot be excluded. No final test result was used to choose a checkpoint.

|Class|Train|Validation|Test|Total|
|---|---:|---:|---:|---:|
|Stapler|37|4|5|46|
|Pen|284|4|4|292|
|Pencil|13|3|2|18|
|Glasses|83|4|5|92|
|Total|417|15|16|448|

All 448 decoded images have distinct pixel hashes and one valid box. Median box area is 28.4%. Training-only RGB means were (0.5943, 0.5483, 0.5043) and population standard deviations were (0.2788, 0.2832, 0.2934), excluding padding. Images are padded to a square without stretching. Figures with photos are included in the private project ZIP. In a GitHub checkout, generate them with the README commands.

The project ZIP includes the class grid in `outputs/samples.png` and the augmentation comparison in `outputs/augmentation.png`.
![Box area distribution](outputs/box_sizes.png)

## Model

A custom PyTorch module contains **625,432 trainable parameters**. All parameters are initialized from scratch. The 320-pixel input preserves more detail for thin shafts and tips than 192 pixels, at extra computation cost. A stride-four stem reduces early activation cost. It can still lose fine detail. Width increases as area falls. Residual blocks allow additional convolutions without discarding earlier features.

```text
RGB 320×320 → 5×5 stride 4 → 16×80×80 → 24×40×40
  → 40×20×20 + residual block ────────────────┐
  → 64×10×10 + two residual blocks            │
      ├── global mean → dropout 0.2 → 4 logits│
      └── nearest upsample ×2 → concatenate ←─┘
          → 1×1 conv → 16×20×20 → 6400 → 64 → 4 sigmoid values
```

Global pooling allows identification across locations. The box head keeps the spatial grid and combines fine and coarse features. It predicts normalized center x, center y, width and height. Inference reverses padding and rounding and clips edges in upright original-image pixels.

## Training and selection

Two CPU runs started with seed 42 and identical initialization. Each epoch used 192 replacement draws in 24 batches of eight with inverse class frequency weights. This gives each class equal expected sampling probability. Some common examples can be skipped and rare images repeated. AdamW used weight decay 0.05, OneCycleLR with peak 0.001 and gradient norm clipping at 5. Both runs had a 24-epoch limit and patience seven on validation loss.

The objective was cross-entropy with 0.05 label smoothing plus 5 times Smooth L1 on normalized coordinates (beta 0.1), 2 times mean (1 − generalized IoU), and 0.4 times Smooth L1 on log widths and heights (beta 0.3). Relative size error makes an oversized prediction on a narrow pen matter more. Training augmentation applied flips, quarter turns, small affine transforms with transformed corners, color jitter and occasional blur. The baseline disabled all these transforms.

|Run|Stopped|Best epoch|Validation loss|Class correct|Mean IoU|
|---|---:|---:|---:|---:|---:|
|With augmentation|22|15|2.093|8/15|0.590|
|Without augmentation|15|8|2.491|7/15|0.532|

Augmentation won on validation loss and improved mean IoU by 0.0585. The classification gap is only one photo. The baseline learned repeated training samples rapidly, consistent with overfitting. A single split cannot establish a reliable effect size.

![With augmentation](checkpoints/augmented_curves.png)
![Without augmentation](checkpoints/noaug_curves.png)

## Held-out results

CPU predictions at original image resolution gave **50% class accuracy**, **0.460 mean IoU** and **43.75% detection accuracy**. IoU divides overlap area by union area. A detection needs both the right class and IoU ≥ 0.50. Each test image changes accuracy by 6.25 percentage points. Rows below give actual classes and columns give predictions.

|Actual|Stapler|Pen|Pencil|Glasses|
|---|---:|---:|---:|---:|
|Stapler|4|0|0|1|
|Pen|0|1|0|3|
|Pencil|0|2|0|0|
|Glasses|2|0|0|3|

The project ZIP includes the eight test predictions in `outputs/test/examples.jpg`. Green boxes are labels. Dashed orange boxes are predictions. Run `python evaluate.py` to regenerate this figure after adding the data.

The figure pairs the strongest and weakest detection per class. IDs refer to photo_NNNN.jpg. The explanations describe visible patterns and possible causes.

* **0461 and 0857.** The red stapler on wood is well separated (0.71). The dark, blurry stapler among papers is called glasses. Its box includes background above and below (0.35).
* **0938 and 0132.** The diagonal silver pen passes (0.60). The upright pen is called glasses. The box expands toward the detached cap and misses the lower shaft (0.18).
* **0838 and 0894.** Both pencils are called pens. The box on the keyboard includes the monitor stand (0.24). The other includes much of the hand and is four times the labelled height (0.17). The scarcity of pencil examples and weak tip detail are plausible contributors.
* **0305 and 0256.** Isolated dark frames on white pass (0.74). Red glasses near an apple are called a stapler. The prediction covers the apple and misses the frame edges (0.42).

## Next experiment

Collect original still photos of pencils and matched pens, varying tip, angle, background, distance and position. Add more desk scenes for all classes and reserve a completely new desk for final testing. Replace low-resolution crops. Compare 192 and 320 on identical validation data, and test a more spatially constrained box head on thin objects. Use a new test set after any model changes.
