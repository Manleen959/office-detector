# Office Object Detection

## Objective

Locate one office object and identify it as Stapler, Pen, Pencil or Glasses. The final program must return the label and box coordinates in the input image's pixel space on CPU.

## Data collection and quality

Record the real photo counts, scenes, lighting, objects and backgrounds. Document exclusions and manual checks of the boxes. Link to [image sources](SOURCES.md).

## Data splits

Report the counts per class for training, validation and testing. Explain how keeping each scene in one split reduces leakage. Compute normalisation statistics from training photos only.

## Model and training

Include the architecture, measured trainable parameter count, training settings, loss and hardware. Explain how the image transformations also move the box.

## Evaluation

Compare training with and without augmentation using validation performance. After model selection, report test accuracy, mean intersection over union, a confusion matrix and failure cases. Include the CPU prediction check.
