# Medical Coding Intelligence Platform

## Complete Technical Documentation

A comprehensive AI-powered platform for medical code prediction, MedDRA term mapping, code validation, and audit risk analysis using state-of-the-art transformer models.

---

## Table of Contents

1. [Overview](#overview)
2. [Architecture](#architecture)
3. [Features](#features)
4. [Technology Stack](#technology-stack)
5. [Installation](#installation)
6. [Configuration](#configuration)
7. [API Reference](#api-reference)
8. [Services](#services)
9. [Frontend](#frontend)
10. [Deployment](#deployment)
11. [Testing](#testing)
12. [Data Formats](#data-formats)
13. [Model Training](#model-training)
14. [Troubleshooting](#troubleshooting)

---

## Overview

The Medical Coding Intelligence Platform is an end-to-end solution designed to assist healthcare professionals with:

- **Automated ICD-10 Code Prediction**: Extract diagnosis codes from clinical text using ClinicalBERT/BioBERT
- **MedDRA Term Mapping**: Map patient conditions to standardized MedDRA dictionary terms using PubMedBERT
- **Code Validation**: Rule-based validation of ICD-10 and CPT code combinations
- **Audit Risk Assessment**: ML-powered anomaly detection and revenue impact estimation

### Key Benefits

- Reduces manual coding time by up to 70%
- Improves coding accuracy and consistency
- Identifies potential audit risks before claim submission
- Standardizes adverse event reporting with MedDRA terms

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                          STREAMLIT FRONTEND                              │
│   • Clinical Text Input  • Code Predictions  • MedDRA Mapping           │
│   • Code Validation      • Risk Dashboard    • CSV Export               │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │ HTTP/REST
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                           FASTAPI BACKEND                                │
│                                                                          │
│  ┌────────────────┐  ┌────────────────┐  ┌────────────────┐             │
│  │  /predict-codes │  │ /meddra/predict│  │ /validate-codes│             │
│  └───────┬────────┘  └───────┬────────┘  └───────┬────────┘             │
│          │                   │                   │                       │
│  ┌───────▼────────┐  ┌───────▼────────┐  ┌───────▼────────┐             │
│  │ ICD Predictor  │  │MedDRA Predictor│  │Rule Validator  │             │
│  │ (ClinicalBERT) │  │  (PubMedBERT)  │  │  (Rule-based)  │             │
│  └────────────────┘  └────────────────┘  └────────────────┘             │
│                                                                          │
│  ┌────────────────┐  ┌────────────────┐                                 │
│  │  /audit-risk   │  │    /health     │                                 │
│  └───────┬────────┘  └────────────────┘                                 │
│          │                                                               │
│  ┌───────▼────────┐  ┌────────────────┐                                 │
│  │Risk Analyzer   │  │Revenue Predictor│                                │
│  │(IsolationForest)│  │   (XGBoost)    │                                │
│  └────────────────┘  └────────────────┘                                 │
└─────────────────────────────────────────────────────────────────────────┘
```

### Project Structure

```
medical-coding-platform/
├── backend/                    # FastAPI application
│   ├── app/
│   │   ├── main.py            # Application entry point
│   │   ├── config.py          # Configuration management
│   │   ├── models/
│   │   │   ├── ml_models.py   # ML model loader
│   │   │   └── schemas.py     # Pydantic schemas
│   │   ├── routers/
│   │   │   ├── predict.py     # ICD-10 prediction endpoints
│   │   │   ├── meddra.py      # MedDRA prediction endpoints
│   │   │   ├── validate.py    # Validation endpoints
│   │   │   └── audit.py       # Audit risk endpoints
│   │   ├── services/
│   │   │   ├── icd_predictor.py      # ICD prediction service
│   │   │   ├── meddra_predictor.py   # MedDRA prediction service
│   │   │   ├── rule_validator.py     # Rule validation service
│   │   │   └── risk_analyzer.py      # Risk analysis service
│   │   └── utils/
│   │       └── logging_config.py     # Logging configuration
│   ├── tests/                 # Unit and integration tests
│   ├── Dockerfile
│   └── requirements.txt
│
├── frontend/                  # Streamlit application
│   ├── app.py                # Main Streamlit app
│   ├── Dockerfile
│   └── requirements.txt
│
├── rule_engine/              # Rule-based validation
│   ├── icd10_rules.py       # ICD-10 validation rules
│   ├── cpt_rules.py         # CPT validation rules
│   └── validation_engine.py # Unified validation engine
│
├── risk_module/              # ML-based risk analysis
│   ├── anomaly_detector.py  # Isolation Forest for anomalies
│   └── revenue_predictor.py # XGBoost for revenue impact
│
├── data/                     # Data files
│   ├── icd10_codes.csv      # ICD-10 code reference
│   ├── cpt_codes.csv        # CPT code reference
│   ├── meddra_terms.json    # MedDRA terminology
│   └── validation_rules.json # Validation rules
│
├── models/                   # Trained model weights
├── notebooks/                # Training notebooks
├── devops/                   # Deployment configs
│   ├── k8s/                 # Kubernetes manifests
│   └── nginx/               # Nginx configuration
│
├── docker-compose.yml
├── docker-compose.prod.yml
├── Makefile
└── README.md
```

---

## Features

### 1. ICD-10 Code Prediction

Predict ICD-10 diagnosis codes from clinical text using transformer-based NLP models.

**Capabilities:**
- Multi-label classification supporting 500+ ICD-10 codes
- Confidence scores for each prediction
- Attention-based text highlighting
- Batch prediction support

**Example:**
```python
# Input
"Patient presents with chest pain and shortness of breath. 
History of hypertension and type 2 diabetes."

# Output
[
    {"code": "R07.9", "description": "Chest pain, unspecified", "confidence": 0.92},
    {"code": "R06.02", "description": "Shortness of breath", "confidence": 0.88},
    {"code": "I10", "description": "Essential hypertension", "confidence": 0.85},
    {"code": "E11.9", "description": "Type 2 diabetes mellitus", "confidence": 0.82}
]
```

### 2. MedDRA Term Prediction

Map patient conditions to MedDRA (Medical Dictionary for Regulatory Activities) terms using semantic similarity with transformer embeddings.

**Capabilities:**
- Semantic matching using PubMedBERT, BioBERT, ClinicalBERT, or SapBERT
- Full MedDRA hierarchy support (SOC → HLGT → HLT → PT → LLT)
- Synonym matching
- Confidence and similarity scores

**MedDRA Hierarchy Levels:**
| Level | Name | Description |
|-------|------|-------------|
| SOC | System Organ Class | Highest level (e.g., "Nervous system disorders") |
| HLGT | High Level Group Term | Groups by anatomy, pathology (e.g., "Headaches") |
| HLT | High Level Term | Groups related preferred terms (e.g., "Headaches NEC") |
| PT | Preferred Term | Distinct descriptor (e.g., "Headache") |
| LLT | Lowest Level Term | Most specific, includes synonyms |

**Supported Transformer Models:**
| Model | Path | Best For |
|-------|------|----------|
| PubMedBERT | microsoft/BiomedNLP-PubMedBERT | Biomedical text (default) |
| BioBERT | dmis-lab/biobert-base-cased-v1.2 | General biomedical |
| ClinicalBERT | emilyalsentzer/Bio_ClinicalBERT | Clinical narratives |
| SapBERT | cambridgeltl/SapBERT-from-PubMedBERT | Entity linking |
| MiniLM | sentence-transformers/all-MiniLM-L6-v2 | Fast inference |
| MPNet | sentence-transformers/all-mpnet-base-v2 | High accuracy |

### 3. Code Validation

Rule-based validation of ICD-10 and CPT code combinations.

**Validation Checks:**
- Code format validation
- Code existence verification
- Gender-specific code validation
- Age-appropriate code validation
- Mutually exclusive code detection
- Primary/secondary diagnosis rules
- CPT-ICD linkage validation

### 4. Audit Risk Assessment

ML-powered analysis to identify claims with high audit risk.

**Features:**
- Isolation Forest anomaly detection
- Risk score calculation (0-1)
- Risk level classification (Low/Medium/High/Critical)
- Contributing factor analysis
- Revenue impact estimation
- Risk mitigation recommendations

---

## Technology Stack

### Backend
| Technology | Version | Purpose |
|------------|---------|---------|
| Python | 3.9+ | Core language |
| FastAPI | 0.109.0 | Web framework |
| PyTorch | 2.5.1 | Deep learning |
| Transformers | 4.44.0 | Transformer models |
| Sentence-Transformers | 2.2.2 | Semantic similarity |
| scikit-learn | 1.4.0 | ML utilities |
| XGBoost | 2.0.3 | Revenue prediction |
| Pydantic | 2.5.3 | Data validation |
| Loguru | 0.7.2 | Logging |

### Frontend
| Technology | Version | Purpose |
|------------|---------|---------|
| Streamlit | 1.30.0 | Web UI |
| Plotly | 5.18.0 | Visualizations |
| Pandas | 2.1.4 | Data manipulation |

### Infrastructure
| Technology | Purpose |
|------------|---------|
| Docker | Containerization |
| Docker Compose | Multi-container orchestration |
| Kubernetes | Production deployment |
| Nginx | Reverse proxy & SSL |

---

## Installation

### Prerequisites
- Python 3.9+
- Docker & Docker Compose (optional)
- CUDA-compatible GPU (optional, for faster inference)

### Option 1: Local Development

```bash
# Clone repository
git clone <repository-url>
cd medical-coding-platform

# Create virtual environment
python -m venv venv

# Activate (Windows)
.\venv\Scripts\activate
# Activate (Linux/Mac)
source venv/bin/activate

# Install backend dependencies
cd backend
pip install -r requirements.txt

# Install frontend dependencies
cd ../frontend
pip install -r requirements.txt
```

### Option 2: Docker

```bash
# Build and start all services
docker-compose up --build

# Access:
# - Frontend: http://localhost:8501
# - Backend API: http://localhost:8000
# - API Docs: http://localhost:8000/docs
```

### Running Locally

```bash
# Terminal 1: Start backend
cd backend
uvicorn app.main:app --reload --port 8000

# Terminal 2: Start frontend
cd frontend
streamlit run app.py --server.port 8501
```

---

## Configuration

### Environment Variables

Create a `.env` file in the `backend/` directory:

```env
# Application
APP_NAME=Medical Coding Intelligence Platform
APP_VERSION=1.0.0
DEBUG=false
LOG_LEVEL=INFO

# API Settings
API_HOST=0.0.0.0
API_PORT=8000
API_WORKERS=4
CORS_ORIGINS=http://localhost:8501,http://localhost:3000

# Model Settings
MODEL_PATH=./models/icd10_model_inference.pt
MODEL_NAME=emilyalsentzer/Bio_ClinicalBERT
MAX_SEQUENCE_LENGTH=512
BATCH_SIZE=16
NUM_LABELS=500
PREDICTION_THRESHOLD=0.3
TOP_K_PREDICTIONS=10

# Risk Module
ANOMALY_CONTAMINATION=0.1
REVENUE_MODEL_PATH=./models/revenue_model.pkl
ANOMALY_MODEL_PATH=./models/anomaly_model.pkl

# Data Paths
DATA_DIR=./data
ICD10_CODES_PATH=./data/icd10_codes.csv
CPT_CODES_PATH=./data/cpt_codes.csv
RULES_PATH=./data/validation_rules.json
```

---

## API Reference

### Base URL
```
http://localhost:8000
```

### Health Check

```http
GET /health
```

**Response:**
```json
{
  "status": "healthy",
  "version": "1.0.0",
  "model_loaded": true,
  "timestamp": "2026-02-20T10:30:00Z",
  "components": {
    "api": "healthy",
    "model": "healthy",
    "meddra_predictor": "healthy",
    "validation_engine": "healthy",
    "risk_analyzer": "healthy"
  }
}
```

---

### ICD-10 Code Prediction

#### Predict Codes

```http
POST /predict-codes
Content-Type: application/json
```

**Request:**
```json
{
  "clinical_text": "Patient presents with chest pain and shortness of breath...",
  "top_k": 10,
  "threshold": 0.3,
  "include_attention": true
}
```

**Response:**
```json
{
  "predictions": [
    {
      "code": "R07.9",
      "description": "Chest pain, unspecified",
      "confidence": 0.92,
      "category": "Symptoms"
    }
  ],
  "processing_time_ms": 145.5,
  "model_version": "1.0.0",
  "text_highlights": [
    {
      "text": "chest pain",
      "start": 25,
      "end": 35,
      "weight": 0.85
    }
  ],
  "input_length": 50
}
```

#### Batch Prediction

```http
POST /predict-codes/batch
Content-Type: application/json
```

**Request:**
```json
{
  "texts": [
    "Patient with hypertension...",
    "Diabetic patient with neuropathy..."
  ],
  "top_k": 5,
  "threshold": 0.3
}
```

---

### MedDRA Term Prediction

#### Predict MedDRA Terms

```http
POST /meddra/predict
Content-Type: application/json
```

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
      "matched_text": "Patient experiencing severe headache...",
      "hierarchy": {
        "soc_code": "10029205",
        "soc_name": "Nervous system disorders",
        "hlgt_code": "10019223",
        "hlgt_name": "Headaches",
        "hlt_code": "10019231",
        "hlt_name": "Headaches NEC",
        "pt_code": "10019211",
        "pt_name": "Headache"
      },
      "synonyms": ["cephalalgia", "head pain", "cranial pain"]
    }
  ],
  "processing_time_ms": 85.2,
  "model_version": "1.0.0",
  "transformer_model": "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext",
  "input_text": "Patient experiencing severe headache...",
  "num_terms_evaluated": 50
}
```

#### Batch MedDRA Prediction

```http
POST /meddra/predict/batch
Content-Type: application/json
```

**Request:**
```json
{
  "conditions": [
    "Patient has fever and cough",
    "Severe joint pain with swelling"
  ],
  "top_k": 3,
  "threshold": 0.4,
  "include_hierarchy": true
}
```

#### Search by Code

```http
GET /meddra/search/{code}
```

**Example:** `GET /meddra/search/10019211`

#### Get Hierarchy

```http
GET /meddra/hierarchy/{pt_code}
```

**Example:** `GET /meddra/hierarchy/10019211`

#### List Available Models

```http
GET /meddra/models
```

**Response:**
```json
{
  "current_model": "pubmedbert",
  "current_model_path": "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext",
  "available_models": {
    "pubmedbert": {
      "path": "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext",
      "description": "Pre-trained on PubMed abstracts and full text"
    },
    "biobert": {
      "path": "dmis-lab/biobert-base-cased-v1.2",
      "description": "Pre-trained on biomedical literature"
    }
  }
}
```

#### Get Statistics

```http
GET /meddra/stats
```

---

### Code Validation

```http
POST /validate-codes
Content-Type: application/json
```

**Request:**
```json
{
  "icd_codes": ["I10", "E11.9", "J44.1"],
  "cpt_codes": ["99213", "93000"],
  "patient_age": 65,
  "patient_gender": "M"
}
```

**Response:**
```json
{
  "is_valid": true,
  "issues": [],
  "valid_codes": ["I10", "E11.9", "J44.1"],
  "invalid_codes": [],
  "warnings": []
}
```

---

### Audit Risk Assessment

```http
POST /audit-risk
Content-Type: application/json
```

**Request:**
```json
{
  "icd_codes": ["I50.9", "I10", "E11.9"],
  "cpt_codes": ["99223"],
  "claim_amount": 5000.00,
  "provider_specialty": "cardiology",
  "patient_age": 72,
  "length_of_stay": 3
}
```

**Response:**
```json
{
  "risk_score": 0.35,
  "risk_level": "medium",
  "anomaly_detected": false,
  "risk_factors": [
    {
      "factor": "claim_amount",
      "impact": 0.15,
      "description": "Claim amount is above average for specialty"
    }
  ],
  "estimated_revenue_impact": 450.00,
  "recommendations": [
    "Verify medical necessity documentation for high-cost procedures",
    "Ensure all diagnoses are supported by clinical findings"
  ],
  "confidence": 0.82
}
```

---

## Services

### ICD Predictor Service

Located at `backend/app/services/icd_predictor.py`

```python
from app.services.icd_predictor import icd_predictor_service

# Single prediction
response = icd_predictor_service.predict_codes(request)

# Batch prediction
response = icd_predictor_service.batch_predict(request)
```

### MedDRA Predictor Service

Located at `backend/app/services/meddra_predictor.py`

```python
from app.services.meddra_predictor import meddra_predictor

# Load the model
meddra_predictor.load()

# Predict terms
result = meddra_predictor.predict(
    patient_condition="Patient has headache and nausea",
    top_k=5,
    threshold=0.3,
    include_hierarchy=True,
    include_synonyms=True
)

# Search by code
term = meddra_predictor.search_by_code("10019211")

# Get hierarchy
hierarchy = meddra_predictor.get_hierarchy("10019211")
```

### Rule Validator Service

Located at `backend/app/services/rule_validator.py`

```python
from app.services.rule_validator import rule_validator_service

# Validate codes
result = rule_validator_service.validate(
    icd_codes=["I10", "E11.9"],
    cpt_codes=["99213"],
    patient_age=65,
    patient_gender="M"
)
```

### Risk Analyzer Service

Located at `backend/app/services/risk_analyzer.py`

```python
from app.services.risk_analyzer import risk_analyzer_service

# Analyze risk
result = risk_analyzer_service.analyze(request)
```

---

## Frontend

The Streamlit frontend provides a user-friendly interface with 5 main pages:

### 1. Code Prediction Page
- Enter clinical text
- View predicted ICD-10 codes with confidence scores
- Text highlighting for influential spans
- Quick example buttons

### 2. MedDRA Terms Page
- Enter patient condition description
- View matched MedDRA terms with hierarchy
- Confidence gauges and similarity scores
- Export results to CSV

### 3. Code Validation Page
- Enter ICD-10 and CPT codes
- Set patient demographics
- View validation results and issues

### 4. Risk Analysis Page
- Enter claim details
- View risk score and level
- See contributing factors
- Get recommendations

### 5. About Page
- Platform documentation
- Technology stack info
- Usage notes

---

## Deployment

### Docker Compose (Development)

```bash
docker-compose up -d
```

### Docker Compose (Production)

```bash
docker-compose -f docker-compose.yml -f docker-compose.prod.yml up -d
```

### Kubernetes

```bash
# Apply all manifests
kubectl apply -f devops/k8s/

# Or use kustomize
cd devops/k8s
kubectl apply -k .
```

Kubernetes resources included:
- Namespace
- ConfigMap
- Deployments (backend, frontend)
- Services
- Ingress
- HPA (Horizontal Pod Autoscaler)
- PVC (Persistent Volume Claim)

---

## Testing

### Run All Tests

```bash
cd backend
pytest tests/ -v
```

### Run Specific Test Files

```bash
# MedDRA tests
pytest tests/test_meddra.py -v

# Prediction tests
pytest tests/test_predict.py -v

# Validation tests
pytest tests/test_validate.py -v

# Audit tests
pytest tests/test_audit.py -v
```

### Test Coverage

```bash
pytest tests/ --cov=app --cov-report=html
```

---

## Data Formats

### MedDRA Terms JSON

```json
{
  "version": "27.0",
  "terms": [
    {
      "llt_code": "10019211",
      "llt_name": "Headache",
      "pt_code": "10019211",
      "pt_name": "Headache",
      "hlt_code": "10019231",
      "hlt_name": "Headaches NEC",
      "hlgt_code": "10019223",
      "hlgt_name": "Headaches",
      "soc_code": "10029205",
      "soc_name": "Nervous system disorders",
      "synonyms": ["cephalalgia", "head pain"]
    }
  ]
}
```

### ICD-10 Codes CSV

```csv
code,description,category,chapter
I10,Essential (primary) hypertension,Diseases of the circulatory system,9
E11.9,Type 2 diabetes mellitus without complications,Endocrine diseases,4
```

### CPT Codes CSV

```csv
code,description,category,rvu
99213,Office visit - established patient (low complexity),Evaluation and Management,1.3
93000,Electrocardiogram complete,Diagnostic Cardiology,0.54
```

### Validation Rules JSON

```json
{
  "mutually_exclusive": [
    ["I10", "I15.0"],
    ["E10.9", "E11.9"]
  ],
  "gender_specific": {
    "male_only": ["N40", "N41.0"],
    "female_only": ["N80", "O00"]
  },
  "age_specific": {
    "pediatric_only": ["P07", "P08"],
    "adult_only": ["I25.1"]
  }
}
```

---

## Model Training

### ICD-10 Classifier Training

Use the provided Jupyter notebook: `notebooks/train_icd10_classifier.ipynb`

1. Upload to Google Colab (for free GPU)
2. Enable GPU runtime
3. Upload preprocessed training data
4. Run all cells
5. Download trained model to `models/` directory

### Training Data Format

```csv
text,labels
"Patient with chest pain...",I20.9;R07.9
"Diabetic patient...",E11.9;E11.42
```

---

## Troubleshooting

### Common Issues

**1. Model not loading**
```
ERROR: Model file not found
```
**Solution:** Ensure model file exists at the configured path or run in demo mode.

**2. CUDA out of memory**
```
CUDA out of memory
```
**Solution:** Reduce batch size or use CPU inference.

**3. MedDRA predictor not loading**
```
MedDRA predictor not loaded
```
**Solution:** Check `data/meddra_terms.json` exists and transformer model can be downloaded.

**4. CORS errors**
```
Access-Control-Allow-Origin error
```
**Solution:** Update `CORS_ORIGINS` in `.env` to include frontend URL.

### Performance Tuning

- **GPU Inference:** Set `CUDA_VISIBLE_DEVICES=0` for GPU acceleration
- **Batch Size:** Increase `BATCH_SIZE` for better throughput (requires more memory)
- **Workers:** Increase `API_WORKERS` for more concurrent requests
- **Model Selection:** Use `minilm` for faster inference, `pubmedbert` for better accuracy

---

## License

This project is a student educational project. Not intended for actual clinical use.

---

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make changes and add tests
4. Submit a pull request

---

## Contact

For questions or issues, create a GitHub issue or contact the project maintainers.
