# MedDRA Feature Documentation

## Medical Dictionary for Regulatory Activities (MedDRA) Term Prediction

This document provides detailed documentation for the MedDRA term prediction feature.

---

## Overview

The MedDRA prediction feature maps patient condition descriptions to standardized MedDRA dictionary terms using transformer-based semantic similarity matching.

### What is MedDRA?

MedDRA (Medical Dictionary for Regulatory Activities) is an international medical terminology used in:
- Adverse event reporting
- Clinical trials
- Regulatory submissions
- Pharmacovigilance

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    MedDRA Prediction Flow                    │
└─────────────────────────────────────────────────────────────┘

┌──────────────┐    ┌─────────────────┐    ┌────────────────┐
│ Patient      │    │ Transformer     │    │ Pre-computed   │
│ Condition    │───▶│ Embedding       │───▶│ Term           │
│ Text         │    │ (PubMedBERT)    │    │ Embeddings     │
└──────────────┘    └─────────────────┘    └────────┬───────┘
                                                     │
                           ┌─────────────────────────┘
                           │
                           ▼
                    ┌──────────────────┐
                    │ Cosine           │
                    │ Similarity       │
                    │ Computation      │
                    └────────┬─────────┘
                             │
                             ▼
                    ┌──────────────────┐
                    │ Top-K Ranking    │
                    │ & Filtering      │
                    └────────┬─────────┘
                             │
                             ▼
                    ┌──────────────────┐
                    │ Response with    │
                    │ Hierarchy &      │
                    │ Confidence       │
                    └──────────────────┘
```

---

## MedDRA Hierarchy

MedDRA uses a 5-level hierarchical structure:

```
System Organ Class (SOC)
    └── High Level Group Term (HLGT)
            └── High Level Term (HLT)
                    └── Preferred Term (PT)
                            └── Lowest Level Term (LLT)
```

### Hierarchy Example

```
SOC:  Nervous system disorders
  └── HLGT: Headaches
        └── HLT:  Headaches NEC
              └── PT:   Headache
                    └── LLT:  Headache
                          └── LLT:  Cephalalgia (synonym)
                          └── LLT:  Head pain (synonym)
```

### Level Descriptions

| Level | Code | Description |
|-------|------|-------------|
| **SOC** | System Organ Class | Highest level, groups by etiology, site, or purpose |
| **HLGT** | High Level Group Term | Groups HLTs by anatomy, pathology, physiology |
| **HLT** | High Level Term | Groups related PTs by shared attributes |
| **PT** | Preferred Term | Distinct descriptor for a symptom/diagnosis |
| **LLT** | Lowest Level Term | Most specific, includes synonyms |

---

## Supported Transformer Models

| Model | ID | Description | Use Case |
|-------|-----|-------------|----------|
| **PubMedBERT** | `pubmedbert` | Pre-trained on PubMed full text | Default, best accuracy for biomedical |
| **BioBERT** | `biobert` | Pre-trained on PubMed + PMC | General biomedical NLP |
| **ClinicalBERT** | `clinicalbert` | Pre-trained on MIMIC-III | Clinical narratives |
| **SapBERT** | `sapbert` | Self-alignment for entity linking | Best for exact term matching |
| **MiniLM** | `minilm` | Lightweight sentence transformer | Fast inference |
| **MPNet** | `mpnet` | High-quality embeddings | Semantic similarity |

### Model Selection Guide

- **Accuracy priority**: Use `pubmedbert` or `sapbert`
- **Speed priority**: Use `minilm`
- **Clinical notes**: Use `clinicalbert`
- **General purpose**: Use `biobert`

---

## API Endpoints

### 1. Predict MedDRA Terms

```http
POST /meddra/predict
```

**Request:**
```json
{
  "patient_condition": "Patient experiencing severe migraine with aura, nausea, and photophobia",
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
      "confidence": 0.94,
      "semantic_similarity": 0.89,
      "matched_text": "Patient experiencing severe migraine...",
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
  "processing_time_ms": 78.5,
  "model_version": "1.0.0",
  "transformer_model": "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext",
  "input_text": "Patient experiencing severe migraine...",
  "num_terms_evaluated": 50
}
```

### 2. Batch Prediction

```http
POST /meddra/predict/batch
```

### 3. Search by Code

```http
GET /meddra/search/{code}
```

### 4. Get Hierarchy

```http
GET /meddra/hierarchy/{pt_code}
```

### 5. List Models

```http
GET /meddra/models
```

### 6. Get Statistics

```http
GET /meddra/stats
```

---

## Implementation Details

### MedDRATermPredictor Class

```python
class MedDRATermPredictor:
    """
    Service for predicting MedDRA terms from patient condition descriptions.
    """
    
    def __init__(self, model_name="pubmedbert", meddra_path=None, device=None):
        """Initialize predictor."""
        
    def load(self) -> bool:
        """Load transformer model and MedDRA terms."""
        
    def predict(
        self,
        patient_condition: str,
        top_k: int = 5,
        threshold: float = 0.3,
        include_hierarchy: bool = True,
        include_synonyms: bool = False
    ) -> Dict[str, Any]:
        """Predict MedDRA terms for a condition."""
        
    def batch_predict(self, conditions: List[str], ...) -> Dict[str, Any]:
        """Batch prediction for multiple conditions."""
        
    def search_by_code(self, code: str) -> Optional[Dict]:
        """Search term by MedDRA code."""
        
    def get_hierarchy(self, pt_code: str) -> Optional[Dict]:
        """Get full hierarchy for a preferred term."""
```

### Embedding Process

1. **Tokenization**: Convert text to tokens using model tokenizer
2. **Encoding**: Pass through transformer to get contextual embeddings
3. **Pooling**: Mean pooling over token embeddings
4. **Normalization**: L2 normalize for cosine similarity

```python
def _get_embedding(self, texts: List[str]) -> np.ndarray:
    # Tokenize
    encoded = self.tokenizer(texts, padding=True, truncation=True, 
                             max_length=512, return_tensors='pt')
    
    # Get embeddings
    with torch.no_grad():
        outputs = self.model(**encoded)
        embeddings = self._mean_pooling(outputs, encoded['attention_mask'])
        embeddings = F.normalize(embeddings, p=2, dim=1)
    
    return embeddings.cpu().numpy()
```

### Similarity Computation

```python
def _cosine_similarity(self, query_embedding, term_embeddings):
    # Since embeddings are normalized, cosine = dot product
    return np.dot(term_embeddings, query_embedding.T).flatten()
```

---

## Data Format

### MedDRA Terms JSON Structure

```json
{
  "version": "27.0",
  "description": "MedDRA hierarchical terminology",
  "hierarchy_levels": ["SOC", "HLGT", "HLT", "PT", "LLT"],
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
      "synonyms": ["cephalalgia", "head pain", "cranial pain"]
    }
  ]
}
```

### Adding New Terms

1. Edit `data/meddra_terms.json`
2. Add new term following the structure above
3. Restart the application (embeddings will be recomputed)

---

## Pydantic Schemas

### Request Schemas

```python
class MedDRARequest(BaseModel):
    patient_condition: str = Field(..., min_length=3, max_length=10000)
    top_k: int = Field(default=5, ge=1, le=20)
    threshold: float = Field(default=0.3, ge=0.0, le=1.0)
    include_hierarchy: bool = Field(default=True)
    include_synonyms: bool = Field(default=False)

class BatchMedDRARequest(BaseModel):
    conditions: List[str] = Field(..., min_length=1, max_length=50)
    top_k: int = Field(default=5, ge=1, le=20)
    threshold: float = Field(default=0.3, ge=0.0, le=1.0)
    include_hierarchy: bool = Field(default=True)
```

### Response Schemas

```python
class MedDRAHierarchy(BaseModel):
    soc_code: str
    soc_name: str
    hlgt_code: str
    hlgt_name: str
    hlt_code: str
    hlt_name: str
    pt_code: str
    pt_name: str

class MedDRATermPrediction(BaseModel):
    llt_code: str
    llt_name: str
    confidence: float
    semantic_similarity: float
    matched_text: str
    hierarchy: Optional[MedDRAHierarchy] = None
    synonyms: Optional[List[str]] = None

class MedDRAResponse(BaseModel):
    predictions: List[MedDRATermPrediction]
    processing_time_ms: float
    model_version: str
    transformer_model: str
    input_text: str
    num_terms_evaluated: int
```

---

## Usage Examples

### Python SDK

```python
import requests

BASE_URL = "http://localhost:8000"

def predict_meddra(condition: str, top_k: int = 5):
    """Predict MedDRA terms for a condition."""
    response = requests.post(
        f"{BASE_URL}/meddra/predict",
        json={
            "patient_condition": condition,
            "top_k": top_k,
            "include_hierarchy": True,
            "include_synonyms": True
        }
    )
    return response.json()

# Example usage
result = predict_meddra("Patient has severe headache with nausea")
for pred in result["predictions"]:
    print(f"{pred['llt_name']}: {pred['confidence']:.1%}")
```

### cURL

```bash
# Single prediction
curl -X POST http://localhost:8000/meddra/predict \
  -H "Content-Type: application/json" \
  -d '{
    "patient_condition": "Patient experiencing dizziness and fatigue",
    "top_k": 3,
    "include_hierarchy": true
  }'

# Search by code
curl http://localhost:8000/meddra/search/10019211

# Get hierarchy
curl http://localhost:8000/meddra/hierarchy/10019211

# Get stats
curl http://localhost:8000/meddra/stats
```

---

## Frontend Integration

The Streamlit frontend includes a dedicated MedDRA Terms page:

### Features
- Text input for patient condition
- Quick example buttons
- Confidence gauges
- Full hierarchy display
- Synonym listing
- CSV export

### Location
- Navigation: "🏷️ MedDRA Terms"
- Function: `render_meddra_page()` in `frontend/app.py`

---

## Testing

### Test File: `tests/test_meddra.py`

```python
class TestMedDRAEndpoints:
    def test_predict_meddra_terms(self, client):
        """Test prediction endpoint."""
        
    def test_batch_predict_meddra(self, client):
        """Test batch prediction."""
        
    def test_search_by_code(self, client):
        """Test code search."""

class TestMedDRAService:
    def test_service_initialization(self):
        """Test service init."""
        
    def test_supported_models(self):
        """Test model config."""

class TestMedDRASchemas:
    def test_meddra_request_schema(self):
        """Test request validation."""
```

### Running Tests

```bash
# Run MedDRA tests
pytest tests/test_meddra.py -v

# With coverage
pytest tests/test_meddra.py --cov=app/services/meddra_predictor
```

---

## Performance

### Optimization Strategies

1. **Pre-computed Embeddings**: Term embeddings computed at startup
2. **Batch Processing**: Multiple terms encoded in single forward pass
3. **Normalized Vectors**: Cosine similarity = dot product (faster)
4. **Duplicate Filtering**: Skip already-seen preferred terms

### Benchmarks (Approximate)

| Operation | Time |
|-----------|------|
| Model loading | 5-10s |
| Embedding computation | 2-5s |
| Single prediction | 50-100ms |
| Batch (10 items) | 200-400ms |

---

## Configuration

### Environment Variables

```env
# MedDRA specific
MEDDRA_MODEL=pubmedbert
MEDDRA_DATA_PATH=./data/meddra_terms.json
```

### Service Configuration

```python
# In meddra_predictor.py
SUPPORTED_MODELS = {
    "pubmedbert": "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext",
    "biobert": "dmis-lab/biobert-base-cased-v1.2",
    "clinicalbert": "emilyalsentzer/Bio_ClinicalBERT",
    "sapbert": "cambridgeltl/SapBERT-from-PubMedBERT-fulltext",
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
    "mpnet": "sentence-transformers/all-mpnet-base-v2",
}

DEFAULT_MODEL = "pubmedbert"
```

---

## Troubleshooting

### Common Issues

**1. Model not loading**
```
ERROR: Failed to load MedDRA predictor
```
**Solution**: Check internet connection for model download, or use fallback model.

**2. No predictions returned**
```
{"predictions": []}
```
**Solution**: Lower the threshold parameter or provide more specific condition description.

**3. Slow first request**
```
Request timeout
```
**Solution**: First request loads the model. Increase timeout or pre-warm the service.

### Debug Mode

```python
from loguru import logger

# Enable debug logging
logger.level("DEBUG")
```
