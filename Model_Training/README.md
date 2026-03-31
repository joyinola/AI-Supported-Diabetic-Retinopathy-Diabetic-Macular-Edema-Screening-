# Model Training

This folder contains training and benchmarking work for baseline and multimodal DME models.

## Main Contents
- Baseline notebooks:
  - `aisd-group-3-baslinemodels.ipynb`
  - `aisd-group-3-baslinemodels-1.ipynb`
  - `aisd-group-3-baslinemodels-2.ipynb`
- Benchmark notebook:
  - `multimodal-benchmark-efficientnet-mobilenetv3.ipynb`
- Benchmark output:
  - `benchmark_results.csv`
- Model-specific subfolders:
  - `MobileNet/`
  - `MultiModalEfficientNet_B0/`

## Notes
- This directory is focused on model development and comparative evaluation.
- Trained weights and conversion outputs are stored in the respective subfolders.

## Suggested Run Flow
1. Run baseline notebooks to reproduce starting metrics.
2. Run multimodal benchmark notebook for comparative analysis.
3. Inspect `benchmark_results.csv` to summarize final trade-offs.
4. Continue into model-specific subfolders for architecture-focused experiments.
