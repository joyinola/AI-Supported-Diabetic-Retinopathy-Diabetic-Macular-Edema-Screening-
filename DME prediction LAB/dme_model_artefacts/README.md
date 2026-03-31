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
