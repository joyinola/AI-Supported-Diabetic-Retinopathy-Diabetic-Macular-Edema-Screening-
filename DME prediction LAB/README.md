# 🔬 DME Prediction LAB

![CMD Prediction](IMG%20for%20README/USE%20CASE.png)

Predicts **Diabetic Macular Edema (DME)** from retinal fundus images using deep image embeddings and a soft-voting ensemble of boosting models.

> **Best validation performance:** DME F1 = **0.8026** · ROC-AUC = **0.9521**

---

## 📁 Project Structure

```
DME Prediction LAB/
├── predict_dme.py              ← Inference script
├── dme_model_artefacts/
│   ├── efficientnet_extractor.pt   ← EfficientNet-B2 backbone weights
│   ├── mobilenet_extractor.pt      ← MobileNetV2 backbone weights
│   ├── final_svm.joblib            ← Tuned SVM classifier
│   ├── final_lr.joblib             ← Tuned Logistic Regression classifier
│   ├── final_xgb.joblib            ← Tuned XGBoost classifier
│   ├── scaler.joblib               ← StandardScaler transform
│   ├── pca.joblib                  ← PCA transform (1800-d → 374-d)
│   └── metadata.json               ← Thresholds, metrics, config
```

---

## ⚙️ How It Works

Each image passes through the following pipeline:

```
Retinal Image
     │
     ▼
┌─────────────────────────────┐
│  EfficientNet-B2            │  → 520-d multi-scale embedding
│  (3-stage pooling)          │
└─────────────────────────────┘
┌─────────────────────────────┐
│  MobileNetV2                │  → 1280-d embedding
└─────────────────────────────┘
     │  concatenate → 1800-d
     ▼
 StandardScaler  →  PCA (374 components)
     │
     ▼
┌──────────────────────────────────────────┐
│  SVM  ·  Logistic Regression  ·  XGBoost │
│         Soft Vote (avg probas)           │
│         Threshold = 0.321                │
└──────────────────────────────────────────┘
     │
     ▼
  DME DETECTED / NO DME
```

---

## 🚀 Installation

```bash
pip install torch torchvision timm scikit-learn xgboost lightgbm \
            catboost imbalanced-learn joblib pillow numpy
```

---

## 💻 Usage — Terminal

Place `predict_dme.py` in the same directory as `dme_model_artefacts/`, then run:

### Basic prediction
```bash
python predict_dme.py /path/to/retinal_image.jpg
```

### Show all model scores
```bash
python predict_dme.py /path/to/retinal_image.jpg --verbose
```

### Force a specific model
```bash
python predict_dme.py /path/to/retinal_image.jpg --model svm
python predict_dme.py /path/to/retinal_image.jpg --model lr
python predict_dme.py /path/to/retinal_image.jpg --model xgb
python predict_dme.py /path/to/retinal_image.jpg --model soft_vote
```

### Save the result to JSON
```bash
python predict_dme.py /path/to/retinal_image.jpg --save_result result.json
```

### All options at once
```bash
python predict_dme.py /path/to/retinal_image.jpg --model soft_vote --verbose --save_result result.json
```

---

## 🖥️ Example Output

The screenshot below shows a prediction run on a real retinal fundus image directly from the VS Code terminal:

![DME Prediction Terminal Output](1774115649275_image.png)

The model correctly identifies **DME** in the image with a **confidence of 89.8%**, using the Soft Vote ensemble at the optimised threshold of 0.507.

---

## 📓 Usage — Jupyter Notebook

### Step 1 — Import the script

```python
import sys, torch
sys.path.append('/path/to/DME prediction LAB')   # folder containing predict_dme.py

from predict_dme import load_artefacts, extract_features, predict
```

### Step 2 — Load artefacts once

```python
device    = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
artefacts = load_artefacts('./dme_model_artefacts', device)
```

### Step 3 — Predict a single image

```python
image_path = '/path/to/retinal_image.jpg'

features = extract_features(image_path, artefacts, device)
result   = predict(image_path, features, artefacts,
                   model_choice='soft_vote', verbose=True)

print(result)
# {
#   'prediction' : 'DME',
#   'probability': 0.9118,
#   'threshold'  : 0.507,
#   'confidence' : 89.8,
#   'model_used' : 'soft_vote',
#   'all_probas' : {'svm': 0.87, 'lr': 0.93, 'xgb': 0.94, 'soft_vote': 0.91}
# }
```

### Step 4 — Batch predict over a folder

```python
from pathlib import Path
import pandas as pd

image_dir = Path('/path/to/images/')
rows = []

for img_path in sorted(image_dir.glob('*.jpg')):
    features = extract_features(str(img_path), artefacts, device)
    result   = predict(str(img_path), features, artefacts,
                       model_choice='soft_vote', verbose=False)
    rows.append({'image': img_path.name, **result})

results_df = pd.DataFrame(rows)
results_df.head()
```

### Step 5 — Predict on a DataFrame with an `image_path` column

```python
def predict_row(row):
    feats  = extract_features(row['image_path'], artefacts, device)
    result = predict(row['image_path'], feats, artefacts,
                     model_choice='soft_vote', verbose=False)
    return pd.Series({
        'dme_prediction' : result['prediction'],
        'dme_probability': result['probability'],
        'dme_confidence' : result['confidence'],
    })

df[['dme_prediction', 'dme_probability', 'dme_confidence']] = df.apply(predict_row, axis=1)
df[['image_path', 'dme', 'dme_prediction', 'dme_probability']].head()
```

---

## 📊 Model Performance

| Model | Accuracy | Weighted F1 | DME F1 | ROC-AUC |
|---|---|---|---|---|
| v1 Baseline LR (reference) | 0.9114 | 0.9124 | 0.7578 | 0.9321 |
| Tuned SVM (default thresh) | 0.9318 | 0.9287 | 0.7857 | 0.9448 |
| Tuned LR (default thresh) | 0.9045 | 0.9079 | 0.7558 | 0.9528 |
| Tuned XGB (default thresh) | 0.9114 | 0.9092 | 0.7347 | 0.9349 |
| Soft Vote (default thresh) | 0.9273 | 0.9253 | 0.7808 | 0.9537 |
| Tuned SVM (opt thresh) | 0.9341 | 0.9317 | 0.7972 | 0.9448 |
| Tuned LR (opt thresh) | 0.9227 | 0.9227 | 0.7821 | 0.9528 |
| Tuned XGB (opt thresh) | 0.9273 | 0.9218 | 0.7576 | 0.9349 |
| **Soft Vote (opt thresh)** ✅ | **0.9227** | **0.9248** | **0.7976** | **0.9537** |

> The **Soft Vote ensemble with optimal threshold (0.321)** is selected as the default model.

---

## 🗂️ CLI Reference

| Argument | Default | Description |
|---|---|---|
| `image_path` | *(required)* | Path to the retinal image |
| `--artefacts` | `./dme_model_artefacts` | Path to the artefacts directory |
| `--model` | `soft_vote` | Model to use: `svm`, `lr`, `xgb`, `soft_vote` |
| `--verbose` | `False` | Show all individual model scores |
| `--save_result` | `None` | Save JSON result to this path |

---

## 🏥 Dataset

Training used two publicly available retinal fundus datasets:

- **IDRiD** — Indian Diabetic Retinopathy Image Dataset
- **Messidor-2** — French multicentre diabetic retinopathy screening dataset

Combined: **2,199 images** · 82.3% No-DME · 17.7% DME

---

## 📝 Notes

- The script auto-detects GPU (`cuda`) and falls back to CPU if unavailable.
- The XGBoost version warning about serialization is harmless — the model loads and runs correctly.
- For best results, use high-quality fundus photographs with the optic disc centred.
