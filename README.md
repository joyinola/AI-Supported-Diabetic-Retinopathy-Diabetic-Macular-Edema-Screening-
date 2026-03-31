# Artificial Intelligence System Design Project

End-to-end project for diabetic retinopathy image preprocessing, multimodal model training, and diabetic macular edema (DME) inference.

This repository is organized to support three stages:
1. Data exploration and preprocessing experiments.
2. Model training and benchmarking (MobileNet + EfficientNet variants).
3. Deployment-oriented inference and model artefact conversion.

## Repository Structure

```text
.
├── README.md
├── Pre-Processing/
│   ├── eda-diabetic-retinopathy.ipynb
│   ├── image-compression-and-grayscale.ipynb
│   └── README.md
├── Model_Training/
│   ├── aisd-group-3-baslinemodels.ipynb
│   ├── aisd-group-3-baslinemodels-1.ipynb
│   ├── aisd-group-3-baslinemodels-2.ipynb
│   ├── multimodal-benchmark-efficientnet-mobilenetv3.ipynb
│   ├── benchmark_results.csv
│   ├── MobileNet/
│   │   ├── aisd-group-3-baseline-reproducible_MobileV2net.ipynb
│   │   ├── *_best.pth
│   │   ├── mobilenet_multimodal_tflite/
│   │   └── README.md
│   ├── MultiModalEfficientNet_B0/
│   │   ├── MultiModalEfficientNet_B0.ipynb
│   │   ├── *_best.pth
│   │   └── README.md
│   └── README.md
└── DME prediction LAB/
    ├── predict_dme.py
    ├── dme-boosting-final.ipynb
    ├── dme-explainability.ipynb
    ├── dme_model_artefacts/
    │   ├── Converter.ipynb
    │   ├── metadata.json
    │   ├── *.pt / *.joblib
    │   ├── efficientnet_tflite/
    │   ├── mobilenet_tflite/
    │   └── README.md
    ├── IMG for README/
    │   └── README.md
    └── README.md
```

## What Is Included

- Jupyter notebooks for EDA, preprocessing, baseline modeling, and multimodal benchmarking.
- Trained model checkpoints (`.pth`, `.pt`) and classical ML artefacts (`.joblib`).
- An inference CLI script (`predict_dme.py`) for single-image DME prediction.
- ONNX/TFLite conversion assets for deployment experiments.

## Prerequisites

- Python 3.9+ (3.10 recommended)
- pip
- Optional GPU support for faster feature extraction with PyTorch

## Environment Setup

From the repository root:

```bash
python -m venv .venv
```

Activate the environment:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

```bash
# macOS/Linux
source .venv/bin/activate
```

Install required packages used by the inference pipeline and notebooks:

```bash
pip install --upgrade pip
pip install numpy pillow joblib torch torchvision timm xgboost onnx onnx2tf jupyter
```

Notes:
- `xgboost` is required because `predict_dme.py` loads `final_xgb.joblib`.
- `onnx2tf` is only required for conversion workflows (not basic inference).

## Quick Start: Run DME Inference

The fastest way to validate this repository is to run inference with the provided artefacts.

From repository root:

```bash
python "DME prediction LAB/predict_dme.py" "path/to/retinal_image.jpg"
```

Optional flags:

```bash
# Use a specific classifier head
python "DME prediction LAB/predict_dme.py" "path/to/image.jpg" --model svm

# Show detailed per-model probabilities
python "DME prediction LAB/predict_dme.py" "path/to/image.jpg" --verbose

# Save structured JSON output
python "DME prediction LAB/predict_dme.py" "path/to/image.jpg" --save_result result.json

# Override artefact directory if needed
python "DME prediction LAB/predict_dme.py" "path/to/image.jpg" --artefacts "DME prediction LAB/dme_model_artefacts"
```

## Inference Pipeline Details

`predict_dme.py` performs the following steps:
1. Loads metadata and all trained artefacts from `DME prediction LAB/dme_model_artefacts/`.
2. Extracts deep features from two backbones:
   - EfficientNet-B2 multi-scale extractor (`520` features)
   - MobileNetV2 extractor (`1280` features)
3. Concatenates features (`1800` total), applies scaler, then PCA reduction.
4. Runs three classifiers (`SVM`, `LR`, `XGB`) plus `soft_vote` aggregation.
5. Applies model-specific thresholds from `metadata.json` and prints final prediction.

Current metadata summary (from `metadata.json`):
- Best model: `soft_vote`
- Best DME F1: `0.8026`
- ROC-AUC: `0.9521`
- Input image size: `288 x 288`

## Notebook Workflow (Suggested Order)

1. `Pre-Processing/eda-diabetic-retinopathy.ipynb`
2. `Pre-Processing/image-compression-and-grayscale.ipynb`
3. `Model_Training/aisd-group-3-baslinemodels.ipynb` (and variant notebooks)
4. `Model_Training/multimodal-benchmark-efficientnet-mobilenetv3.ipynb`
5. `DME prediction LAB/dme-boosting-final.ipynb`
6. `DME prediction LAB/dme-explainability.ipynb`
7. `DME prediction LAB/dme_model_artefacts/Converter.ipynb` (ONNX/TFLite conversion)

## Conversion Notes (ONNX/TFLite)

- Conversion logic is in `DME prediction LAB/dme_model_artefacts/Converter.ipynb`.
- The notebook exports backbone extractors to ONNX and then converts to TFLite.
- Existing conversion outputs are already committed in:
  - `efficientnet_tflite/`
  - `mobilenet_tflite/`

## Important Path Notes

- Some directories contain spaces, such as `DME prediction LAB/` and `IMG for README/`.
- Always quote file paths in shell commands when working across platforms.

## Reproducibility Notes

- Use the provided artefact files exactly as shipped when reproducing inference results.
- Keep `metadata.json`, extractor weights, scaler/PCA, and classifier files in sync.
- If you regenerate any model artefact, update related notebooks and metadata together.

## Limitations

- No single lockfile (`requirements.txt` or `environment.yml`) is currently included.
- Dataset files are not stored in this repository.
- Notebook outputs may vary across hardware/software versions.

## Troubleshooting

- `Image not found`:
  - Confirm the image path exists and is quoted if it includes spaces.
- `Artefacts directory not found`:
  - Verify `--artefacts` points to `DME prediction LAB/dme_model_artefacts`.
- `ModuleNotFoundError`:
  - Reinstall missing dependencies in the active virtual environment.
- CUDA/GPU issues:
  - The script automatically falls back to CPU when CUDA is unavailable.

## Folder-Level Documentation

Additional details are available in:
- `Pre-Processing/README.md`
- `Model_Training/README.md`
- `Model_Training/MobileNet/README.md`
- `Model_Training/MultiModalEfficientNet_B0/README.md`
- `DME prediction LAB/README.md`
- `DME prediction LAB/dme_model_artefacts/README.md`
- `DME prediction LAB/IMG for README/README.md`

## License and Usage

No explicit license file is currently included in the repository. If this project will be distributed publicly, add a `LICENSE` file and usage/citation policy.
