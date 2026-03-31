# DME Model Artefacts

This folder stores trained model artefacts and conversion outputs used by the DME prediction pipeline.

## Main Contents
- Extractor weights and classifiers:
  - `efficientnet_extractor.pt`
  - `mobilenet_extractor.pt`
  - `final_lr.joblib`
  - `final_svm.joblib`
  - `final_xgb.joblib`
  - `scaler.joblib`
  - `pca.joblib`
- Conversion notebook:
  - `Converter.ipynb`
- Metadata:
  - `metadata.json`
- Deployment exports:
  - `efficientnet_tflite/`
  - `mobilenet_tflite/`

## Notes
- Treat this folder as the source of deployment-ready artefacts.
- Keep model versioning consistent with metadata updates.

## Suggested Usage
1. Use `metadata.json` to verify thresholds, feature dimensions, and expected input size.
2. Use extractor and classifier artefacts with `predict_dme.py` for inference.
3. Use `Converter.ipynb` when you need fresh ONNX/TFLite exports from `.pt` weights.
