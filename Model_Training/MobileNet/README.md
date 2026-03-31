# MobileNet Training Assets

This folder contains MobileNet-focused training notebooks, saved checkpoints, and conversion outputs.

## Main Contents
- Training notebook:
  - `aisd-group-3-baseline-reproducible_MobileV2net.ipynb`
- Saved checkpoints:
  - `ORIGINAL_RGB_best.pth`
  - `GRAYSCALE_best.pth`
  - `GRAYSCALE_+_COMPRESSED_best.pth`
- Deployment conversion output:
  - `mobilenet_multimodal_tflite/`

## Notes
- Checkpoint names indicate the image preprocessing variant used during training.
- The TFLite directory contains exported artifacts for deployment experiments.

## Suggested Usage
1. Start with `aisd-group-3-baseline-reproducible_MobileV2net.ipynb` to reproduce training.
2. Compare checkpoint performance across RGB, grayscale, and compressed+grayscale variants.
3. Use `mobilenet_multimodal_tflite/` artefacts for mobile/deployment testing.
