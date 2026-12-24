# OfficeNet · detecting one office item per photo

**17 of 20 test photos had the right class. Nine of 20 also had a sufficiently accurate box.** The most useful next improvement is tighter boxes for narrow objects.

## Dataset and evaluation design

The dataset contains 124 real images. The original set had 40 owner photos and 12 credited public images. Six new recordings contributed 32 full hand views and 40 single-target crops. These are 72 stills, not 72 independent scenes. The earlier guide advised against video frames. This version uses stills at the owner's subsequent request, so their eligibility should be confirmed. The first blanket recording was excluded. See SOURCES.md for provenance and the limits of AI-assisted annotation.

Each RGB JPEG has a 640-pixel long edge. There is one tight box per target. Full pen tips, clips and visible glasses arms are included. Visual inspection of sample sheets informed manual coordinate selection and corrections. A script checked file membership, unique decoded pixels, dimensions, box bounds, class counts and scene isolation. More than one crop may come from a frame. All crops of the same scene remain together. Related frames and reused physical items still limit the independence of results.

| Class | Training | Validation | Test | Total |
|---|---:|---:|---:|---:|
| Stapler | 21 | 5 | 5 | 31 |
| Pen | 21 | 5 | 5 | 31 |
| Pencil | 21 | 5 | 5 | 31 |
| Glasses | 21 | 5 | 5 | 31 |
| Total | 84 | 20 | 20 | 124 |

Training used 20 tile photos, eight public photos, 32 hand views and 24 sofa crops. Validation used 16 kitchen crops and four public images. The original 20 wooden desk views stayed together for testing. This measures a change of setting with some familiar objects. One setting cannot establish performance on arbitrary desks or unfamiliar products.

Training pixels alone yielded RGB means (0.56887, 0.52013, 0.47941) and standard deviations (0.26089, 0.24207, 0.23208) on a 0–1 scale. Padding is excluded. The median labelled region covers 14.2% of its photo. The complete archive includes outputs/samples.png, outputs/box_sizes.png and outputs/augmentation.png. GitHub users can regenerate these private figures with the commands in README.md.

## A compact convolutional network

The custom PyTorch model has **554,424 trainable parameters**. The 2.25 MB checkpoint contains weights, normalization values, class order and training metadata. Both runs started with random weights.

```text
RGB image   3 × 192 × 192
      ↓     3 × 3 convolution with stride 2
           16 × 96 × 96
      ↓     four downsampling stages with residual connections
           32 × 48 × 48 → 48 × 24 × 24 → 64 × 12 × 12 → 96 × 6 × 6
                 ├─ global average → dropout 0.3 → linear → 4 scores
                 └─ 1 × 1 conv → 32 × 6 × 6 → 128 → sigmoid → cx, cy, w, h
```

The 192-pixel square input reduces CPU cost over the earlier 320-pixel model, at the risk of losing thin details. Padding preserves aspect ratio. Five stride reductions give a 6 × 6 feature map. Increasing width as resolution falls lets deeper layers combine appearance cues at lower spatial cost. Residual paths help gradients reach early layers. Averaging helps classify items at varying locations. The box head retains positions because they determine the four coordinates. The CPU predictor reverses the padding and actual rounded resize along both axes before clipping and rounding to original image pixels.

## Training and the augmentation comparison

The training loop used seed 42, batch size 8, AdamW, weight decay 0.05, a one-cycle schedule with maximum learning rate 0.001, gradient norm clipping at 5 and a maximum of 65 epochs. Training stopped after 20 epochs without reduced validation loss. The objective adds cross-entropy with 0.05 label smoothing, five times Smooth L1 with beta 0.1 and twice the generalized IoU loss. The last term supplies a localization signal even for disjoint boxes. A separate 16-image memorization check reached 100% classification and 0.756 mean IoU. Those weights were discarded.

Training augmentation used random horizontal flips, quarter turns, small rotations, translation, scaling, color changes and occasional blur. Each geometric transform moves the four box corners. Crops losing more than 30% of the enclosing box are rejected. No random transforms were used for validation or test.

| Run | Epochs run | Selected epoch | Validation loss | Class accuracy | Mean IoU |
|---|---:|---:|---:|---:|---:|
| With augmentation | 65 | 47 | 2.268 | 65% | 0.449 |
| Without augmentation | 55 | 35 | 2.576 | 55% | 0.439 |

The lowest validation loss selected epoch 47 of the augmented run. Augmentation gained two correct labels and about 0.010 mean IoU. At the selected baseline epoch, unaugmented training classification was already perfect. Its weaker validation performance is consistent with memorization. The small validation sample makes the exact gain uncertain. The archive includes training and validation curves in checkpoints/augmented_curves.png and checkpoints/noaug_curves.png, with a CSV per run.

A separate validation check averaged eight rotations and reflections after reversing the box transforms. Original-pixel mean IoU rose from 0.450 to 0.482, but both methods detected nine of 20 objects. The final predictor uses one pass to reduce CPU work. Small differences from the training table reflect clipping and pixel rounding.

## Test results

A detection needs the correct label and intersection over union (IoU) of at least 0.5. IoU is the intersection area of the two rectangles divided by their union area. Mean IoU across all photos was **0.485**. Classification accuracy was **85%**, while detection accuracy was **45%**. Eight correct labels had inaccurate boxes. Three labels were incorrect.

Rows show the actual class. The four middle columns count predictions. The right column also requires a good box.

| Actual | Stapler | Pen | Pencil | Glasses | Detected |
|---|---:|---:|---:|---:|---:|
| Stapler | 5 | 0 | 0 | 0 | 5/5 |
| Pen | 1 | 4 | 0 | 0 | 2/5 |
| Pencil | 1 | 0 | 3 | 1 | 0/5 |
| Glasses | 0 | 0 | 0 | 5 | 2/5 |

### Eight examples

The file outputs/test/examples.jpg shows the stronger and weaker detection for each class. Green marks the reference and dashed orange marks the prediction. The selection ranks success first, then IoU. All eight happen to have the correct label. For a separate classification error, pen_002 was labelled Stapler despite an IoU of 0.731.

| Photo | IoU | Explanation |
|---|---:|---|
| stapler_001 | 0.799 | Both ends and most of the height fit. |
| stapler_002 | 0.528 | The upper arm extends above the box. Enough of the body overlaps to pass. |
| pen_003 | 0.753 | The prediction follows the length of the horizontal pen closely. |
| pen_005 | 0.245 | The prediction spans 156 pixels across a 62-pixel-wide box and includes the space above it. |
| pencil_005 | 0.383 | The top of the prediction extends 149 pixels above the labelled object. |
| pencil_001 | 0.157 | The model uses a 222-pixel-tall box around a 36-pixel-tall object. The extra background dominates the union. |
| glasses_003 | 0.679 | The box misses part of the upper arms but covers most of both lenses. |
| glasses_005 | 0.298 | The box extends 183 pixels too high, including space near the cable. |

### Next experiment

Collect independent single-object photos of different pencils and pens, especially horizontal and vertical ones on cluttered desks. Compare a higher-resolution box head on validation data. Reserve a fresh test scene for later development, since this desk has now been evaluated. The current experiment does not establish webcam or live-video accuracy.
