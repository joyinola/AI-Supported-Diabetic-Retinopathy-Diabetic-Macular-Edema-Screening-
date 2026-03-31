# Pre-Processing

This folder contains exploratory data analysis (EDA) and image preprocessing workflows used before model training.

## Main Contents
- `eda-diabetic-retinopathy.ipynb`: Dataset exploration and distribution analysis.
- `image-compression-and-grayscale.ipynb`: Image preprocessing experiments (compression and grayscale transformations).

## Notes
- Outputs from these notebooks inform feature quality and training data preparation.
- Keep preprocessing assumptions documented inside notebook markdown cells.

## Suggested Usage
1. Start with `eda-diabetic-retinopathy.ipynb` to understand class balance and image characteristics.
2. Run `image-compression-and-grayscale.ipynb` to evaluate preprocessing variants.
3. Use findings here to guide training experiments in `Model_Training/`.
