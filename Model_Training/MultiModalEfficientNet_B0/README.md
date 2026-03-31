# MultiModal EfficientNet-B0 Training Assets

This folder contains EfficientNet-B0 multimodal training resources and best-performing checkpoint files.

## Main Contents
- Training notebook:
  - `MultiModalEfficientNet_B0.ipynb`
- Saved checkpoints:
  - `ORIGINAL_RGB_best.pth`
  - `GRAYSCALE_best.pth`
  - `GRAYSCALE_+_COMPRESSED_best.pth`

## Notes
- Checkpoint naming reflects the preprocessing strategy used.
- Use the notebook to reproduce training and evaluation details.

## Suggested Usage
1. Run `MultiModalEfficientNet_B0.ipynb` to reproduce training and validation runs.
2. Compare checkpoint behavior by preprocessing variant (`ORIGINAL_RGB`, `GRAYSCALE`, `GRAYSCALE_+_COMPRESSED`).
3. Keep exported results aligned with benchmark comparisons in `Model_Training/`.
