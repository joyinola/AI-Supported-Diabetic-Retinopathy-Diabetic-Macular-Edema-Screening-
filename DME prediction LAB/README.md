# DME Prediction LAB

This folder contains the end-to-end deliverables for diabetic macular edema (DME) prediction, including model inference scripts, explainability notebooks, and model artefacts used for deployment.

## Main Contents
- `predict_dme.py`: Inference pipeline script for DME prediction.
- `dme-boosting-final.ipynb`: Final boosting-based model experimentation notebook.
- `dme-explainability.ipynb`: Model explainability and interpretation notebook.
- `dme_model_artefacts/`: Saved model components and converted deployment files.
- `IMG for README/`: Images used in project documentation.

## Notes
- Keep large binary artefacts in `dme_model_artefacts/`.
- Use notebooks for analysis and the Python script for reproducible execution.

## Recommended Execution Order
1. `dme-boosting-final.ipynb`
2. `dme-explainability.ipynb`
3. `predict_dme.py` for command-line inference

## Quick Inference Command
```bash
python "DME prediction LAB/predict_dme.py" "path/to/retinal_image.jpg"
```
