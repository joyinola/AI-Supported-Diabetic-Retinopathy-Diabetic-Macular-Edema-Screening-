#!/usr/bin/env python3
"""
predict_dme.py — DME Inference Script
======================================
Loads the best trained model artefacts and predicts whether an image
shows Diabetic Macular Edema (DME).

Usage
-----
    python predict_dme.py /path/to/retinal_image.jpg
    python predict_dme.py /path/to/image.jpg --artefacts ./dme_model_artefacts
    python predict_dme.py /path/to/image.jpg --model svm      # force a specific model
    python predict_dme.py /path/to/image.jpg --verbose        # show all model scores

Outputs
-------
    PREDICTION : DME DETECTED  (confidence: 87.3%)
    or
    PREDICTION : NO DME        (confidence: 94.1%)
"""

import argparse
import json
import os
import sys

import joblib
import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import timm
from PIL import Image


# ─────────────────────────────────────────────────────────────────────────────
# Backbone definitions (must match training exactly)
# ─────────────────────────────────────────────────────────────────────────────

class MultiScaleExtractor(nn.Module):
    """EfficientNet-B2 with 3-stage multi-scale pooling → 520-d vector."""
    def __init__(self):
        super().__init__()
        backbone    = timm.create_model('efficientnet_b2', pretrained=False, features_only=True)
        self.stages = backbone
        self.pool   = nn.AdaptiveAvgPool2d((1, 1))
        self.out_dim = 520  # 48 + 120 + 352

    def forward(self, x):
        feats  = self.stages(x)
        pooled = [torch.flatten(self.pool(f), 1) for f in feats[2:]]
        return torch.cat(pooled, dim=1)


class MobileNetExtractor(nn.Module):
    """MobileNetV2 backbone with classifier removed → 1280-d vector."""
    def __init__(self):
        super().__init__()
        backbone      = torchvision.models.mobilenet_v2(weights=None)
        self.features = backbone.features
        self.pool     = nn.AdaptiveAvgPool2d((1, 1))
        self.out_dim  = 1280

    def forward(self, x):
        return torch.flatten(self.pool(self.features(x)), 1)


# ─────────────────────────────────────────────────────────────────────────────
# Loader
# ─────────────────────────────────────────────────────────────────────────────

def load_artefacts(artefacts_dir: str, device: torch.device):
    """Load all saved artefacts and return them as a dict."""
    print(f"[load] Reading artefacts from: {artefacts_dir}")

    # ── Metadata ─────────────────────────────────────────────────────────────
    meta_path = os.path.join(artefacts_dir, 'metadata.json')
    if not os.path.exists(meta_path):
        sys.exit(f"[error] metadata.json not found in {artefacts_dir}")
    with open(meta_path) as f:
        meta = json.load(f)

    print(f"[load] Best model  : {meta['best_model'].upper()}  "
          f"(DME F1={meta['best_dme_f1']:.4f}, ROC-AUC={meta['best_roc_auc']:.4f})")

    # ── Backbones ────────────────────────────────────────────────────────────
    eff_model = MultiScaleExtractor().to(device)
    eff_model.load_state_dict(
        torch.load(os.path.join(artefacts_dir, 'efficientnet_extractor.pt'),
                   map_location=device)
    )
    eff_model.eval()

    mob_model = MobileNetExtractor().to(device)
    mob_model.load_state_dict(
        torch.load(os.path.join(artefacts_dir, 'mobilenet_extractor.pt'),
                   map_location=device)
    )
    mob_model.eval()
    print("[load] Backbones loaded.")

    # ── Transforms ───────────────────────────────────────────────────────────
    scaler = joblib.load(os.path.join(artefacts_dir, 'scaler.joblib'))
    pca    = joblib.load(os.path.join(artefacts_dir, 'pca.joblib'))
    print(f"[load] Scaler + PCA loaded  "
          f"(PCA: {meta['combined_feat_dim']}-d → {meta['n_pca_components']}-d).")

    # ── Classifiers ──────────────────────────────────────────────────────────
    models = {
        'svm': joblib.load(os.path.join(artefacts_dir, 'final_svm.joblib')),
        'lr' : joblib.load(os.path.join(artefacts_dir, 'final_lr.joblib')),
        'xgb': joblib.load(os.path.join(artefacts_dir, 'final_xgb.joblib')),
    }
    print("[load] Classifiers loaded  (SVM · LR · XGBoost).")

    return {
        'meta'      : meta,
        'eff_model' : eff_model,
        'mob_model' : mob_model,
        'scaler'    : scaler,
        'pca'       : pca,
        'models'    : models,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Feature extraction
# ─────────────────────────────────────────────────────────────────────────────

def extract_features(image_path: str, artefacts: dict, device: torch.device) -> np.ndarray:
    """Open an image, run both backbones, scale, and PCA-reduce."""
    meta = artefacts['meta']

    transform = transforms.Compose([
        transforms.Resize((meta['img_size'], meta['img_size'])),
        transforms.ToTensor(),
        transforms.Normalize(mean=meta['rgb_mean'], std=meta['rgb_std']),
    ])

    try:
        image = Image.open(image_path).convert('RGB')
    except Exception as e:
        sys.exit(f"[error] Could not open image '{image_path}': {e}")

    tensor = transform(image).unsqueeze(0).to(device)   # (1, 3, H, W)

    with torch.no_grad():
        feat_eff = artefacts['eff_model'](tensor).cpu().numpy()   # (1, 520)
        feat_mob = artefacts['mob_model'](tensor).cpu().numpy()   # (1, 1280)

    combined = np.hstack([feat_eff, feat_mob])           # (1, 1800)
    scaled   = artefacts['scaler'].transform(combined)   # (1, 1800)
    reduced  = artefacts['pca'].transform(scaled)        # (1, n_components)

    return reduced


# ─────────────────────────────────────────────────────────────────────────────
# Prediction
# ─────────────────────────────────────────────────────────────────────────────

def predict(image_path: str, features: np.ndarray, artefacts: dict, model_choice: str, verbose: bool):
    """Run inference and print result."""
    meta    = artefacts['meta']
    models  = artefacts['models']
    threshs = meta['thresholds']

    # Individual probabilities
    proba = {
        'svm': models['svm'].predict_proba(features)[0, 1],
        'lr' : models['lr'].predict_proba(features)[0, 1],
        'xgb': models['xgb'].predict_proba(features)[0, 1],
    }
    proba['soft_vote'] = float(np.mean(list(proba.values())))

    if verbose:
        print("\n[scores] Individual model probabilities (DME=1):")
        for name, p in proba.items():
            t      = threshs.get(name, 0.5)
            pred   = 'DME' if p >= t else 'NO DME'
            marker = '  ← best' if name == meta['best_model'] else ''
            print(f"  {name:<12}  prob={p:.4f}  thresh={t:.3f}  → {pred}{marker}")

    # Final prediction using chosen model
    chosen_proba  = proba[model_choice]
    chosen_thresh = threshs.get(model_choice, 0.5)
    is_dme        = chosen_proba >= chosen_thresh

    # Confidence = distance from threshold, mapped to [50%, 100%]
    confidence = abs(chosen_proba - chosen_thresh) / max(chosen_thresh, 1 - chosen_thresh)
    confidence = 50 + confidence * 50

    print("\n" + "=" * 50)
    print(f"  IMAGE        : {os.path.basename(image_path)}")
    print(f"  MODEL USED   : {model_choice.upper()}  (DME F1={meta['best_dme_f1']:.4f})")
    print(f"  RAW PROB     : {chosen_proba:.4f}  (threshold={chosen_thresh:.3f})")

    if is_dme:
        print(f"  PREDICTION   : ✅  DME DETECTED   (confidence: {confidence:.1f}%)")
    else:
        print(f"  PREDICTION   : ✅  NO DME          (confidence: {confidence:.1f}%)")

    print("=" * 50)

    return {
        'prediction' : 'DME' if is_dme else 'NO DME',
        'probability': round(float(chosen_proba), 4),
        'threshold'  : round(float(chosen_thresh), 4),
        'confidence' : round(float(confidence), 1),
        'model_used' : model_choice,
        'all_probas' : {k: round(float(v), 4) for k, v in proba.items()},
    }


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    # Default artefacts dir = dme_model_artefacts/ sitting next to this script,
    # regardless of where you call the script from.
    _SCRIPT_DIR      = os.path.dirname(os.path.abspath(__file__))
    _DEFAULT_ARTS    = os.path.join(_SCRIPT_DIR, 'dme_model_artefacts')

    parser = argparse.ArgumentParser(
        description='Predict DME from a retinal fundus image.'
    )
    parser.add_argument(
        'image_path',
        help='Path to the retinal image (JPEG, PNG, etc.)'
    )
    parser.add_argument(
        '--artefacts', default=_DEFAULT_ARTS,
        help=(
            'Path to the saved artefacts directory. '
            f'Defaults to dme_model_artefacts/ next to this script ({_DEFAULT_ARTS})'
        )
    )
    parser.add_argument(
        '--model', default=None,
        choices=['svm', 'lr', 'xgb', 'soft_vote'],
        help='Force a specific model. Defaults to the best model stored in metadata.'
    )
    parser.add_argument(
        '--verbose', action='store_true',
        help='Show individual model scores and probabilities.'
    )
    parser.add_argument(
        '--save_result', default=None,
        help='Optional path to save the JSON result (e.g. result.json).'
    )

    args = parser.parse_args()

    # ── Validate paths ───────────────────────────────────────────────────────
    if not os.path.exists(args.image_path):
        sys.exit(f"[error] Image not found: {args.image_path}")
    if not os.path.isdir(args.artefacts):
        sys.exit(f"[error] Artefacts directory not found: {args.artefacts}")

    # ── Setup ────────────────────────────────────────────────────────────────
    device    = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[info] Device: {device}")

    artefacts = load_artefacts(args.artefacts, device)

    # Decide which model to use
    model_choice = args.model if args.model else artefacts['meta']['best_model']
    print(f"[info] Using model: {model_choice.upper()}")

    # ── Extract & predict ────────────────────────────────────────────────────
    print(f"[info] Extracting features from: {args.image_path}")
    features = extract_features(args.image_path, artefacts, device)

    result = predict(args.image_path, features, artefacts, model_choice, args.verbose)

    # ── Optionally save result ────────────────────────────────────────────────
    if args.save_result:
        result['image_path'] = args.image_path
        with open(args.save_result, 'w') as f:
            json.dump(result, f, indent=2)
        print(f"[info] Result saved to: {args.save_result}")
