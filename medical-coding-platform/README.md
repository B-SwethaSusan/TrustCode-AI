# AI-Powered Medical Coding & Revenue Intelligence Platform

A comprehensive platform for automated ICD-10 code prediction, MedDRA term mapping, validation, and revenue risk analysis using state-of-the-art NLP models.

## 🏗️ Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                        STREAMLIT FRONTEND                        │
│  • Clinical Text Input • Code Predictions • MedDRA • Risk       │
└─────────────────────────────────────────────────────────────────┘
                                   │
                                   ▼
┌─────────────────────────────────────────────────────────────────┐
│                         FASTAPI BACKEND                          │
│  /predict-codes  │  /meddra/predict  │  /validate  │  /audit   │
└─────────────────────────────────────────────────────────────────┘
                                   │
        ┌──────────────┬───────────┼───────────┬──────────────────┐
        ▼              ▼           ▼           ▼                  ▼
┌───────────────┐ ┌──────────┐ ┌─────────────────┐ ┌───────────────┐
│  ICD-10/CPT   │ │  MedDRA  │ │  Rule Validation │ │  Risk Module  │
│  Predictor    │ │ Predictor│ │     Engine       │ │  (ML-based)   │
│  (BERT-based) │ │(PubMedBT)│ │  (Rule-based)    │ │               │
└───────────────┘ └──────────┘ └─────────────────┘ └───────────────┘
```

## 📁 Project Structure

```
medical-coding-platform/
├── notebooks/              # Google Colab training notebooks
│   └── train_icd10_classifier.ipynb
├── backend/                # FastAPI application
│   ├── app/
│   │   ├── main.py        # Application entry point
│   │   ├── config.py      # Configuration management
│   │   ├── models/        # Pydantic schemas & ML models
│   │   ├── routers/       # API endpoints
│   │   ├── services/      # Business logic
│   │   └── utils/         # Utilities
│   ├── Dockerfile
│   └── requirements.txt
├── frontend/               # Streamlit application
│   ├── app.py
│   ├── Dockerfile
│   └── requirements.txt
├── rule_engine/            # ICD-10/CPT validation rules
├── risk_module/            # Anomaly detection & revenue prediction
├── models/                 # Saved model weights
├── data/                   # Data directory
├── k8s/                    # Kubernetes manifests
├── docker-compose.yml
├── .env.example
└── README.md
```

## 🚀 Quick Start

### Prerequisites

- Python 3.9+
- Docker & Docker Compose
- Google Colab account (for training)

### 1. Clone and Setup

```bash
git clone <repository-url>
cd medical-coding-platform

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
.\venv\Scripts\activate  # Windows

# Copy environment file
cp .env.example .env
```

### 2. Train Model (Google Colab)

1. Upload `notebooks/train_icd10_classifier.ipynb` to Google Colab
2. Enable GPU runtime: Runtime → Change runtime type → GPU
3. Upload your preprocessed MIMIC-IV style CSV dataset
4. Run all cells to train the model
5. Download the saved model weights to `models/` directory

### 3. Local Development

```bash
# Install backend dependencies
cd backend
pip install -r requirements.txt

# Run backend
uvicorn app.main:app --reload --port 8000

# In another terminal, install frontend dependencies
cd frontend
pip install -r requirements.txt

# Run frontend
streamlit run app.py --server.port 8501
```

### 4. Docker Deployment

```bash
# Build and run all services
docker-compose up --build

# Services will be available at:
# - Frontend: http://localhost:8501
# - Backend API: http://localhost:8000
# - API Docs: http://localhost:8000/docs
```

### 5. Kubernetes Deployment (Optional)

```bash
# Apply Kubernetes manifests
kubectl apply -f k8s/

# Check deployment status
kubectl get pods
kubectl get services
```

## 📊 API Endpoints

### POST /predict-codes
Predict ICD-10 codes from clinical text.

**Request:**
```json
{
  "clinical_text": "Patient presents with chest pain and shortness of breath...",
  "top_k": 5,
  "threshold": 0.3
}
```

**Response:**
```json
{
  "predictions": [
    {"code": "I20.9", "description": "Angina pectoris, unspecified", "confidence": 0.87},
    {"code": "R06.02", "description": "Shortness of breath", "confidence": 0.82}
  ],
  "processing_time_ms": 145,
  "model_version": "1.0.0"
}
```

### POST /meddra/predict
Map patient conditions to MedDRA dictionary terms using transformer models.

**Request:**
```json
{
  "patient_condition": "Patient experiencing severe headache with nausea and dizziness",
  "top_k": 5,
  "threshold": 0.3,
  "include_hierarchy": true,
  "include_synonyms": true
}
```

**Response:**
```json
{
  "predictions": [
    {
      "llt_code": "10019211",
      "llt_name": "Headache",
      "confidence": 0.92,
      "semantic_similarity": 0.87,
      "hierarchy": {
        "soc_code": "10029205",
        "soc_name": "Nervous system disorders",
        "pt_name": "Headache"
      },
      "synonyms": ["cephalalgia", "head pain"]
    }
  ],
  "processing_time_ms": 85,
  "transformer_model": "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext",
  "num_terms_evaluated": 50
}
```

### POST /validate-codes
Validate ICD-10 and CPT code combinations.

**Request:**
```json
{
  "icd_codes": ["I20.9", "R06.02"],
  "cpt_codes": ["99213"],
  "patient_age": 65,
  "patient_gender": "M"
}
```

### POST /audit-risk
Analyze audit risk and revenue impact.

**Request:**
```json
{
  "icd_codes": ["I20.9"],
  "cpt_codes": ["99213"],
  "claim_amount": 150.00,
  "provider_specialty": "cardiology"
}
```

## 🧪 Testing

```bash
# Run backend tests
cd backend
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=app --cov-report=html
```

## 📈 Model Performance

Expected metrics on MIMIC-IV style dataset:
- Micro F1: ~0.65-0.75
- Macro F1: ~0.45-0.55
- Top-5 Accuracy: ~0.80-0.85

## 🔧 Configuration

Key environment variables (see `.env.example`):

| Variable | Description | Default |
|----------|-------------|---------|
| MODEL_PATH | Path to trained model weights | ./models/icd10_model.pt |
| MAX_SEQUENCE_LENGTH | Maximum input text length | 512 |
| BATCH_SIZE | Inference batch size | 16 |
| LOG_LEVEL | Logging level | INFO |

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## ⚠️ Disclaimer

This is a student project for educational purposes. Not intended for actual clinical use.
The predictions and validations should not replace professional medical coding expertise.

## 📚 References

- [ClinicalBERT Paper](https://arxiv.org/abs/1904.05342)
- [MIMIC-IV Dataset](https://physionet.org/content/mimiciv/2.2/)
- [ICD-10-CM Guidelines](https://www.cdc.gov/nchs/icd/icd-10-cm.htm)
