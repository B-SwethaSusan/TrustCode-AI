# API Reference Documentation

## Medical Coding Intelligence Platform API

**Version:** 1.0.0  
**Base URL:** `http://localhost:8000`  
**API Documentation:** `http://localhost:8000/docs` (Swagger UI)  
**Alternative Docs:** `http://localhost:8000/redoc` (ReDoc)

---

## Table of Contents

1. [Authentication](#authentication)
2. [Health & Status](#health--status)
3. [ICD-10 Code Prediction](#icd-10-code-prediction)
4. [MedDRA Term Prediction](#meddra-term-prediction)
5. [Code Validation](#code-validation)
6. [Audit Risk Assessment](#audit-risk-assessment)
7. [Error Handling](#error-handling)
8. [Rate Limiting](#rate-limiting)

---

## Authentication

Currently, the API does not require authentication. For production deployments, implement API key or OAuth2 authentication.

---

## Health & Status

### GET /health

Check the health status of the API and its components.

**Response:** `200 OK`

```json
{
  "status": "healthy",
  "version": "1.0.0",
  "model_loaded": true,
  "timestamp": "2026-02-20T10:30:00.000000",
  "components": {
    "api": "healthy",
    "model": "healthy",
    "meddra_predictor": "healthy",
    "validation_engine": "healthy",
    "risk_analyzer": "healthy"
  }
}
```

**Status Values:**
- `healthy` - All components operational
- `degraded` - Some components not available (e.g., model not loaded)
- `unhealthy` - Critical failure

---

### GET /

API root endpoint with basic information.

**Response:** `200 OK`

```json
{
  "name": "Medical Coding Intelligence Platform",
  "version": "1.0.0",
  "docs_url": "/docs",
  "health_url": "/health"
}
```

---

## ICD-10 Code Prediction

### POST /predict-codes

Predict ICD-10 diagnosis codes from clinical text using transformer-based NLP.

**Request Headers:**
```
Content-Type: application/json
```

**Request Body:**

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `clinical_text` | string | ✅ | - | Clinical note text (10-50,000 chars) |
| `top_k` | integer | ❌ | 10 | Top predictions to return (1-50) |
| `threshold` | float | ❌ | 0.3 | Minimum confidence (0.0-1.0) |
| `include_attention` | boolean | ❌ | false | Include text highlights |

**Example Request:**
```json
{
  "clinical_text": "Patient is a 65-year-old male presenting with chest pain radiating to left arm. History of hypertension and type 2 diabetes. ECG shows ST segment depression in leads V3-V6. Troponin elevated at 0.5.",
  "top_k": 5,
  "threshold": 0.3,
  "include_attention": true
}
```

**Response:** `200 OK`

```json
{
  "predictions": [
    {
      "code": "I20.9",
      "description": "Angina pectoris, unspecified",
      "confidence": 0.94,
      "category": "Ischemic heart diseases"
    },
    {
      "code": "I10",
      "description": "Essential (primary) hypertension",
      "confidence": 0.89,
      "category": "Hypertensive diseases"
    },
    {
      "code": "E11.9",
      "description": "Type 2 diabetes mellitus without complications",
      "confidence": 0.86,
      "category": "Diabetes mellitus"
    }
  ],
  "processing_time_ms": 145.32,
  "model_version": "1.0.0",
  "text_highlights": [
    {
      "text": "chest pain",
      "start": 45,
      "end": 55,
      "weight": 0.92
    },
    {
      "text": "hypertension",
      "start": 95,
      "end": 107,
      "weight": 0.88
    }
  ],
  "input_length": 52
}
```

**Error Responses:**

| Status | Description |
|--------|-------------|
| `400` | Invalid request parameters |
| `422` | Validation error |
| `500` | Internal server error |
| `503` | Model not loaded |

---

### POST /predict-codes/batch

Batch predict ICD-10 codes for multiple clinical texts.

**Request Body:**

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `texts` | array[string] | ✅ | - | Clinical texts (1-100 items) |
| `top_k` | integer | ❌ | 10 | Top predictions per text |
| `threshold` | float | ❌ | 0.3 | Minimum confidence |

**Example Request:**
```json
{
  "texts": [
    "Patient with uncontrolled hypertension and headache.",
    "Diabetic patient with peripheral neuropathy symptoms."
  ],
  "top_k": 3,
  "threshold": 0.4
}
```

**Response:** `200 OK`

```json
{
  "results": [
    {
      "predictions": [...],
      "processing_time_ms": 89.5,
      "model_version": "1.0.0",
      "input_length": 8
    },
    {
      "predictions": [...],
      "processing_time_ms": 92.1,
      "model_version": "1.0.0",
      "input_length": 7
    }
  ],
  "total_processing_time_ms": 185.6,
  "batch_size": 2
}
```

---

## MedDRA Term Prediction

### POST /meddra/predict

Map patient conditions to MedDRA dictionary terms using semantic similarity.

**Request Body:**

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `patient_condition` | string | ✅ | - | Condition description (3-10,000 chars) |
| `top_k` | integer | ❌ | 5 | Top MedDRA terms to return (1-20) |
| `threshold` | float | ❌ | 0.3 | Minimum confidence (0.0-1.0) |
| `include_hierarchy` | boolean | ❌ | true | Include full MedDRA hierarchy |
| `include_synonyms` | boolean | ❌ | false | Include term synonyms |

**Example Request:**
```json
{
  "patient_condition": "Patient experiencing severe migraine headache with visual aura, nausea, and sensitivity to light. Also reports fatigue and difficulty sleeping.",
  "top_k": 5,
  "threshold": 0.3,
  "include_hierarchy": true,
  "include_synonyms": true
}
```

**Response:** `200 OK`

```json
{
  "predictions": [
    {
      "llt_code": "10019211",
      "llt_name": "Headache",
      "confidence": 0.94,
      "semantic_similarity": 0.89,
      "matched_text": "Patient experiencing severe migraine headache...",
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
    },
    {
      "llt_code": "10028813",
      "llt_name": "Nausea",
      "confidence": 0.87,
      "semantic_similarity": 0.82,
      "matched_text": "Patient experiencing severe migraine headache...",
      "hierarchy": {
        "soc_code": "10017947",
        "soc_name": "Gastrointestinal disorders",
        "hlgt_code": "10017944",
        "hlgt_name": "Gastrointestinal signs and symptoms",
        "hlt_code": "10028817",
        "hlt_name": "Nausea and vomiting symptoms",
        "pt_code": "10028813",
        "pt_name": "Nausea"
      },
      "synonyms": ["feeling sick", "queasy", "sick feeling"]
    }
  ],
  "processing_time_ms": 78.45,
  "model_version": "1.0.0",
  "transformer_model": "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext",
  "input_text": "Patient experiencing severe migraine headache...",
  "num_terms_evaluated": 50
}
```

---

### POST /meddra/predict/batch

Batch predict MedDRA terms for multiple conditions.

**Request Body:**

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `conditions` | array[string] | ✅ | - | Condition descriptions (1-50 items) |
| `top_k` | integer | ❌ | 5 | Top terms per condition |
| `threshold` | float | ❌ | 0.3 | Minimum confidence |
| `include_hierarchy` | boolean | ❌ | true | Include hierarchy |

**Example Request:**
```json
{
  "conditions": [
    "Patient has persistent cough with fever",
    "Severe joint pain and swelling in knees",
    "Skin rash with itching on forearms"
  ],
  "top_k": 3,
  "threshold": 0.4,
  "include_hierarchy": true
}
```

**Response:** `200 OK`

```json
{
  "results": [
    {
      "predictions": [...],
      "processing_time_ms": 65.2,
      "transformer_model": "...",
      "num_terms_evaluated": 50
    },
    {...},
    {...}
  ],
  "total_processing_time_ms": 198.7,
  "batch_size": 3
}
```

---

### GET /meddra/search/{code}

Search for a MedDRA term by code.

**Path Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `code` | string | MedDRA code (LLT, PT, HLT, HLGT, or SOC) |

**Example:** `GET /meddra/search/10019211`

**Response:** `200 OK`

```json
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
  "synonyms": ["cephalalgia", "head pain", "cranial pain"]
}
```

**Error Response:** `404 Not Found`

```json
{
  "detail": "MedDRA term with code '99999999' not found"
}
```

---

### GET /meddra/hierarchy/{pt_code}

Get the full MedDRA hierarchy for a preferred term.

**Path Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `pt_code` | string | MedDRA Preferred Term code |

**Example:** `GET /meddra/hierarchy/10019211`

**Response:** `200 OK`

```json
{
  "llt": {
    "code": "10019211",
    "name": "Headache"
  },
  "pt": {
    "code": "10019211",
    "name": "Headache"
  },
  "hlt": {
    "code": "10019231",
    "name": "Headaches NEC"
  },
  "hlgt": {
    "code": "10019223",
    "name": "Headaches"
  },
  "soc": {
    "code": "10029205",
    "name": "Nervous system disorders"
  }
}
```

---

### GET /meddra/models

List available transformer models for MedDRA prediction.

**Response:** `200 OK`

```json
{
  "current_model": "pubmedbert",
  "current_model_path": "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext",
  "available_models": {
    "pubmedbert": {
      "path": "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext",
      "description": "Microsoft's PubMedBERT - Pre-trained on PubMed abstracts and full text. Best for biomedical text."
    },
    "biobert": {
      "path": "dmis-lab/biobert-base-cased-v1.2",
      "description": "BioBERT - Pre-trained on biomedical literature (PubMed + PMC). Good general biomedical model."
    },
    "clinicalbert": {
      "path": "emilyalsentzer/Bio_ClinicalBERT",
      "description": "Clinical BERT - Pre-trained on MIMIC-III clinical notes. Best for clinical narratives."
    },
    "sapbert": {
      "path": "cambridgeltl/SapBERT-from-PubMedBERT-fulltext",
      "description": "SapBERT - Self-alignment pre-training for medical entity linking. Excellent for term matching."
    },
    "minilm": {
      "path": "sentence-transformers/all-MiniLM-L6-v2",
      "description": "MiniLM - Lightweight and fast sentence transformer. Good balance of speed and accuracy."
    },
    "mpnet": {
      "path": "sentence-transformers/all-mpnet-base-v2",
      "description": "MPNet - High-quality sentence embeddings. Excellent for semantic similarity."
    }
  }
}
```

---

### GET /meddra/stats

Get MedDRA predictor statistics and status.

**Response:** `200 OK`

```json
{
  "is_loaded": true,
  "num_terms": 50,
  "model_name": "pubmedbert",
  "model_path": "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext",
  "device": "cpu",
  "embeddings_computed": true,
  "embedding_dimensions": [50, 768]
}
```

---

## Code Validation

### POST /validate-codes

Validate ICD-10 and CPT code combinations with rule-based checks.

**Request Body:**

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `icd_codes` | array[string] | ✅ | - | ICD-10 codes to validate (1-50) |
| `cpt_codes` | array[string] | ❌ | null | CPT codes to validate |
| `patient_age` | integer | ❌ | null | Patient age (0-150) |
| `patient_gender` | string | ❌ | null | Gender: "M", "F", "O", "U" |

**Example Request:**
```json
{
  "icd_codes": ["I10", "E11.9", "Z87.891"],
  "cpt_codes": ["99213", "93000"],
  "patient_age": 65,
  "patient_gender": "M"
}
```

**Response:** `200 OK`

```json
{
  "is_valid": true,
  "issues": [],
  "valid_codes": ["I10", "E11.9", "Z87.891"],
  "invalid_codes": [],
  "warnings": [
    "Z87.891 is a history code - ensure current conditions are also documented"
  ]
}
```

**Response with Issues:**

```json
{
  "is_valid": false,
  "issues": [
    {
      "code": "N80.0",
      "issue_type": "gender_mismatch",
      "message": "Code N80.0 (Endometriosis) is only applicable to female patients",
      "severity": "error",
      "suggestion": "Remove this code or verify patient gender"
    },
    {
      "code": "I10",
      "issue_type": "missing_specification",
      "message": "Consider using more specific code I10.9",
      "severity": "warning",
      "suggestion": "Review clinical documentation for specificity"
    }
  ],
  "valid_codes": ["E11.9"],
  "invalid_codes": ["N80.0"],
  "warnings": ["Ensure proper documentation supports all diagnosis codes"]
}
```

**Validation Checks Performed:**

| Check | Description |
|-------|-------------|
| Format | Valid ICD-10/CPT code format |
| Existence | Code exists in reference database |
| Gender | Gender-specific code validation |
| Age | Age-appropriate code validation |
| Exclusive | Mutually exclusive code detection |
| Primary | Primary/secondary diagnosis rules |
| Linkage | CPT-ICD code relationship validation |

---

## Audit Risk Assessment

### POST /audit-risk

Assess audit risk for a medical claim using ML-based analysis.

**Request Body:**

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `icd_codes` | array[string] | ✅ | - | ICD-10 diagnosis codes |
| `cpt_codes` | array[string] | ❌ | null | CPT procedure codes |
| `claim_amount` | float | ❌ | null | Total claim amount (USD) |
| `provider_specialty` | string | ❌ | null | Provider specialty |
| `patient_age` | integer | ❌ | null | Patient age (0-150) |
| `length_of_stay` | integer | ❌ | null | Inpatient stay (days) |

**Example Request:**
```json
{
  "icd_codes": ["I50.9", "I10", "E11.9", "J44.1", "N18.3"],
  "cpt_codes": ["99223", "93306", "71046"],
  "claim_amount": 8500.00,
  "provider_specialty": "cardiology",
  "patient_age": 72,
  "length_of_stay": 4
}
```

**Response:** `200 OK`

```json
{
  "risk_score": 0.68,
  "risk_level": "high",
  "anomaly_detected": true,
  "risk_factors": [
    {
      "factor": "num_icd_codes",
      "impact": 0.25,
      "description": "High number of diagnosis codes (5) may attract audit attention"
    },
    {
      "factor": "claim_amount",
      "impact": 0.22,
      "description": "Claim amount $8,500 is above the 85th percentile for cardiology"
    },
    {
      "factor": "length_of_stay",
      "impact": 0.15,
      "description": "Length of stay (4 days) warrants review for medical necessity"
    }
  ],
  "estimated_revenue_impact": 1275.00,
  "recommendations": [
    "Verify medical necessity documentation for all 5 diagnosis codes",
    "Ensure procedure codes are supported by clinical findings",
    "Review length of stay justification documentation",
    "Consider pre-submission audit review for high-risk claims"
  ],
  "confidence": 0.85
}
```

**Risk Levels:**

| Level | Score Range | Description |
|-------|-------------|-------------|
| `low` | 0.0 - 0.3 | Low audit risk |
| `medium` | 0.3 - 0.5 | Moderate risk, routine review recommended |
| `high` | 0.5 - 0.7 | High risk, detailed review required |
| `critical` | 0.7 - 1.0 | Critical risk, manual review mandatory |

---

## Error Handling

All error responses follow this format:

```json
{
  "error": "ErrorType",
  "message": "Human-readable error description",
  "detail": "Additional details or null",
  "timestamp": "2026-02-20T10:30:00.000000"
}
```

### HTTP Status Codes

| Code | Description |
|------|-------------|
| `200` | Success |
| `400` | Bad Request - Invalid parameters |
| `404` | Not Found - Resource not found |
| `422` | Validation Error - Request body validation failed |
| `500` | Internal Server Error |
| `503` | Service Unavailable - Model not loaded |

### Validation Error Example

```json
{
  "error": "Validation Error",
  "message": "Invalid request parameters",
  "detail": [
    {
      "loc": ["body", "clinical_text"],
      "msg": "String should have at least 10 characters",
      "type": "string_too_short"
    }
  ],
  "timestamp": "2026-02-20T10:30:00.000000"
}
```

---

## Rate Limiting

Currently no rate limiting is implemented. For production:

- Implement rate limiting per IP/API key
- Suggested limits:
  - 100 requests/minute for prediction endpoints
  - 1000 requests/minute for search endpoints
  - 10 requests/minute for batch endpoints

---

## SDK Examples

### Python

```python
import requests

BASE_URL = "http://localhost:8000"

# Predict ICD-10 codes
response = requests.post(
    f"{BASE_URL}/predict-codes",
    json={
        "clinical_text": "Patient with chest pain and shortness of breath",
        "top_k": 5
    }
)
predictions = response.json()["predictions"]

# Predict MedDRA terms
response = requests.post(
    f"{BASE_URL}/meddra/predict",
    json={
        "patient_condition": "Severe headache with nausea",
        "top_k": 3,
        "include_hierarchy": True
    }
)
meddra_terms = response.json()["predictions"]
```

### cURL

```bash
# Health check
curl http://localhost:8000/health

# Predict ICD-10 codes
curl -X POST http://localhost:8000/predict-codes \
  -H "Content-Type: application/json" \
  -d '{"clinical_text": "Patient with chest pain", "top_k": 5}'

# Predict MedDRA terms
curl -X POST http://localhost:8000/meddra/predict \
  -H "Content-Type: application/json" \
  -d '{"patient_condition": "Headache and nausea", "top_k": 3}'
```

### JavaScript/Node.js

```javascript
const axios = require('axios');

const BASE_URL = 'http://localhost:8000';

// Predict MedDRA terms
async function predictMedDRA(condition) {
  const response = await axios.post(`${BASE_URL}/meddra/predict`, {
    patient_condition: condition,
    top_k: 5,
    include_hierarchy: true
  });
  return response.data.predictions;
}

// Usage
predictMedDRA('Patient has fever and cough')
  .then(terms => console.log(terms));
```

---

## Changelog

### Version 1.0.0 (2026-02-20)

- Initial release
- ICD-10 code prediction with ClinicalBERT
- MedDRA term prediction with PubMedBERT
- Rule-based code validation
- ML-powered audit risk assessment
- Streamlit frontend
