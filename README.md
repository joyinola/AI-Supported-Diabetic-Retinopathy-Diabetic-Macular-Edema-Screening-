# Artificial Intelligence System Design Project

> **AI-Powered Diabetic Retinopathy & DME Screening Platform**  
> *End-to-end solution: ML Models → Backend API → Mobile App*

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Flutter](https://img.shields.io/badge/Flutter-3.5+-02569B?logo=flutter)](https://flutter.dev)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688?logo=fastapi)](https://fastapi.tiangolo.com)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?logo=pytorch)](https://pytorch.org)

---

## 📋 Table of Contents

- [Project Overview](#-project-overview)
- [System Architecture](#️-system-architecture)
- [Repository Structure](#️-repository-structure)
- [Project Navigation](#-project-navigation)
- [Quick Start](#-quick-start)
- [Integration Flow](#-integration-flow)
- [Contributing](#-contributing)
- [License & Disclaimer](#-license--disclaimer)

---

##  Project Overview

### The Problem
Diabetic Retinopathy (DR) and Diabetic Macular Edema (DME) are leading causes of preventable blindness worldwide. Early detection through retinal screening can prevent vision loss, but access to specialist ophthalmologists is limited in many regions.

### Our Solution
A complete, offline-capable screening system that:

- **Detects DME** using EfficientNet-based feature extraction  
- **Grades DR severity** (5-class: No DR → Proliferative DR) using multimodal MobileNet  
- **Runs entirely on-device** via TensorFlow Lite for privacy and accessibility  
- **Syncs results** to a secure backend for clinical review and longitudinal tracking  
- **Provides clear, actionable recommendations** for patients and healthcare providers

### Key Features

| Feature | Description |
|---------|-------------|
| **Two-Stage AI Pipeline** | DME detection → DR severity classification |
| **Offline-First Mobile App** | Works without internet; syncs when connected |
| **Secure Backend** | JWT auth, encrypted storage, audit trails |
| **Explainable AI** | Grad-CAM visualizations for clinical trust |
| **Low-Resource Optimized** | Quantized TFLite models for edge devices |



## System Architecture
```text
┌─────────────────────────────────────────────────────────────┐
│                    Mobile App (Flutter)                     │
├─────────────────────────────────────────────────────────────┤
│  • Camera/Gallery image capture                             │
│  • On-device TFLite inference:                              │
│    ┌─────────────────────────────────┐                      │
│    │ Stage 1: DME Detection          │                      │
│    │ Model: efficientnet_extractor   │                      │
│    │ Output: [No DME, DME] probs     │                      │
│    └─────────────────────────────────┘                      │
│                      ↓                                      │
│    ┌─────────────────────────────────┐                      │
│    │ Stage 2: DR Severity Grading    │                      │
│    │ Model: mobilenet_multimodal     │                      │
│    │ Input: Image + DME result       │                      │
│    │ Output: [0,1,2,3,4] class probs │                      │
│    └─────────────────────────────────┘                      │
│  • Local storage (GetStorage)                               │
│  • Background sync to backend                               │
└─────────────────┬───────────────────────────────────────────┘
                  │ HTTPS / JWT
                  ▼
┌─────────────────────────────────────────────────────────────┐
│                   Backend API (FastAPI)                     |
├─────────────────────────────────────────────────────────────┤
│  • User authentication & authorization (JWT)                │
│  • Scan upload & metadata management                        │
│  • MinIO object storage for images/results                  │
│  • PostgreSQL for structured data                           │
│  • Redis for token caching & rate limiting                  │
│  • Email notifications (Resend/SMTP)                        │
└─────────────────┬───────────────────────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────────────────────────┐
│                ML Model Training Pipeline                   │
├─────────────────────────────────────────────────────────────┤
│  • Data preprocessing & augmentation                        │
│  • Model training: MobileNetV2, EfficientNet-B0/B2          │
│  • Multimodal fusion (image + clinical features)            │
│  • Export to ONNX → TensorFlow Lite                         │
│  • Model versioning & artifact management                   │
└─────────────────────────────────────────────────────────────┘

```

# Repository Structure

```text
Artificial-Intelligence-System-Design-Project/
├── README.md
├── ml-model/                           # Machine Learning Branch
│   ├── Pre-Processing/                 # EDA, compression, grayscale conversion
│   ├── Model_Training/                 # Baseline & multimodal training notebooks
│   │   ├── MobileNet/                  # MobileNetV2 multimodal models
│   │   └── MultiModalEfficientNet_B0/  # EfficientNet-B0 variants
│   │       └── benchmark_results.csv   # Performance comparisons
│   └── DME prediction LAB/             # Inference CLI, TFLite conversion
│       ├── predict_dme.py              # Command-line inference script
│       └── dme_model_artefacts/        # Trained weights, scalers, converters
├── backend/                            # FastAPI Backend Branch
│   ├── api/
│   │   ├── main.py                     # App entry point
│   │   ├── routers/authentication.py   # Auth endpoints
│   │   ├── services/authentication.py  # Business logic
│   │   ├── database/models/            # SQLModel definitions
│   │   └── utils/email.py              # Transactional email service
│   ├── alembic/                        # Database migrations
│   ├── Dockerfile & docker-compose.yaml # Container setup
│   └── .env.example                    # Configuration template
└── mobile-app/                         # Flutter Mobile Branch
    ├── lib/
    │   ├── app/modules/                # Feature screens (auth, scan, history)
    │   ├── app/services/               # ML inference, API client, storage
    │   └── main.dart                   # App entry point
    └── assets/
        └── model/                      # TFLite models (add your .tflite files)
```

## Project Navigation

This is a multi-component project. Choose your entry point below:

| Module | Purpose | Key Technologies | Documentation |
|--------|---------|------------------|---------------|
| **[ ML Model](./ml-model/README.md)** | Data prep, training, model export | PyTorch, ONNX, TFLite, XGBoost | [View ML README →](./ml-model/README.md) |
| **[ Backend](./backend/README.md)** | User auth, API, storage, email | FastAPI, PostgreSQL, Redis, MinIO, Docker | [View Backend README →](./backend/README.md) |
| **[Mobile App](./mobile-app/README.md)** | On-device inference, UI, sync | Flutter, TFLite, Hive, Image Picker | [View Mobile README →](./mobile-app/README.md) |

### 🔹 Start Here: Choose Your Path

| If you want to... | Go to | Read First |
|------------------|-------|------------|
| **Train or evaluate models** | [`ml-model/`](https://github.com/AI-Solution-to-African-s-Low-Resource/Artificial-Intelligence-System-Design-Project-/tree/ML-Model) | `Pre-Processing/README.md` |
| **Deploy or extend the API** | [`backend/`](https://github.com/AI-Solution-to-African-s-Low-Resource/Artificial-Intelligence-System-Design-Project-/tree/Backend) | `api/README.md` |
| **Build or customize the mobile app** | [`mobile-app/`](https://github.com/AI-Solution-to-African-s-Low-Resource/Artificial-Intelligence-System-Design-Project-/tree/Mobile-APP) | `lib/app/services/README.md` |
| **Run end-to-end testing** | See [Integration Flow](#-integration-flow) | This README |

---

##  Quick Start

### Option A: Run the Mobile App (Fastest Validation)

```bash
# 1. Clone and navigate to mobile app
git clone <repo-url>
cd Artificial-Intelligence-System-Design-Project/mobile-app

# 2. Add your TFLite models to assets/model/
#    - efficientnet_extractor_float32.tflite
#    - mobilenet_multimodal_float32.tflite

# 3. Install dependencies & run
flutter pub get
flutter run
```
### Option B: Full Local Stack (Dev Environment)
```bash
# 1. Start backend services (PostgreSQL, Redis, MinIO)
cd Artificial-Intelligence-System-Design-Project/backend
docker compose up --build -d

# 2. Verify API is running
curl http://localhost:8000/api/health
# → {"status": "ok", "version": "1.0.0"}

# 3. Run mobile app (connects to local backend)
cd ../mobile-app
# Update lib/app/services/api_service.dart:
#   const baseUrl = 'http://10.0.2.2:8000/api'; // Android emulator
flutter run
```
### Option C: Test ML Inference Only
cd Artificial-Intelligence-System-Design-Project/ml-model
```bash
# Setup environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Run DME prediction on a test image
python "DME prediction LAB/predict_dme.py" \
  "Pre-Processing/sample_retinal.jpg" \
  --verbose --save_result output.json
```

# Integration Flow
End-to-End User Journey
```text
graph LR
    A[Patient opens app] --> B[Sign in / Register]
    B --> C[Capture retinal image]
    C --> D[On-device DME inference]
    D --> E{DME detected?}
    E -->|Yes| F[Run DR severity grading]
    E -->|No| G[Still run DR grading<br/>(DME is subset of DR)]
    F --> H[Display results + recommendations]
    G --> H
    H --> I[Save locally]
    I --> J{Online?}
    J -->|Yes| K[Upload to backend]
    J -->|No| L[Queue for later sync]
```

# Contributing
We welcome contributions! Please follow these guidelines:
Branch Strategy
```
main          ← Production-ready code
├── ml-model  ← Model training & export 
├── backend   ← API & infrastructure 
└── mobile-app ← Flutter app 
```
## License & Disclaimer

This project is licensed under the **MIT License** - see the [LICENSE](LICENSE) file for details.

###  MEDICAL DISCLAIMER

**This software is for screening support only and does not constitute a medical diagnosis.**

- All results must be reviewed by qualified healthcare professionals.
- Users should consult their physician for medical advice.
- Do not delay seeking professional medical advice based on app results.
- The developers assume no liability for clinical outcomes.

##  Support & Contact

-  **Bug Reports**: [GitHub Issues](../../issues) ↗
-  **Discussions**: [GitHub Discussions](../../discussions) ↗
-  **Email**: [group3-team@institution.edu](mailto:group3-team@institution.edu) ↗


---

## Acknowledgements

- [EyePACS](https://www.eyepacs.com) ↗ for retinal imaging standards
- TensorFlow Lite, PyTorch, and FastAPI communities
- Our Prof Carine and TAs
