# Developer Guide

## Medical Coding Intelligence Platform

This guide covers development setup, code structure, extending the platform, and best practices.

---

## Table of Contents

1. [Development Setup](#development-setup)
2. [Code Structure](#code-structure)
3. [Adding New Features](#adding-new-features)
4. [Adding New Endpoints](#adding-new-endpoints)
5. [Adding New ML Models](#adding-new-ml-models)
6. [Testing](#testing)
7. [Debugging](#debugging)
8. [Code Style](#code-style)
9. [Performance Optimization](#performance-optimization)

---

## Development Setup

### Prerequisites

- Python 3.9+
- Git
- Docker (optional)
- VS Code (recommended)

### Environment Setup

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

# Install development dependencies
pip install -r backend/requirements.txt
pip install -r frontend/requirements.txt

# Install dev tools
pip install black isort mypy pytest-watch
```

### IDE Configuration (VS Code)

Create `.vscode/settings.json`:

```json
{
  "python.defaultInterpreterPath": "./venv/Scripts/python.exe",
  "python.linting.enabled": true,
  "python.linting.pylintEnabled": false,
  "python.linting.flake8Enabled": true,
  "python.formatting.provider": "black",
  "editor.formatOnSave": true,
  "python.testing.pytestEnabled": true,
  "python.testing.pytestArgs": ["backend/tests"]
}
```

### Running Development Servers

```bash
# Terminal 1: Backend with auto-reload
cd backend
uvicorn app.main:app --reload --port 8000

# Terminal 2: Frontend with auto-reload
cd frontend
streamlit run app.py --server.port 8501 --server.runOnSave true
```

---

## Code Structure

### Backend Architecture

```
backend/app/
├── main.py              # FastAPI application factory
├── config.py            # Settings and configuration
├── models/
│   ├── ml_models.py     # ML model classes (ICD classifier)
│   └── schemas.py       # Pydantic request/response models
├── routers/
│   ├── predict.py       # /predict-codes endpoints
│   ├── meddra.py        # /meddra endpoints
│   ├── validate.py      # /validate-codes endpoints
│   └── audit.py         # /audit-risk endpoints
├── services/
│   ├── icd_predictor.py      # ICD prediction logic
│   ├── meddra_predictor.py   # MedDRA prediction logic
│   ├── rule_validator.py     # Validation logic
│   └── risk_analyzer.py      # Risk analysis logic
└── utils/
    └── logging_config.py     # Logging setup
```

### Key Patterns

#### 1. Service Layer Pattern

All business logic is in the `services/` directory. Routers only handle HTTP concerns.

```python
# routers/meddra.py - HTTP handling only
@router.post("/predict")
async def predict_meddra_terms(request: MedDRARequest):
    result = meddra_predictor.predict(...)  # Delegate to service
    return MedDRAResponse(**result)

# services/meddra_predictor.py - Business logic
class MedDRATermPredictor:
    def predict(self, patient_condition: str, ...):
        # All ML and logic here
        pass
```

#### 2. Singleton Services

Services are instantiated as module-level singletons:

```python
# services/meddra_predictor.py
meddra_predictor = MedDRATermPredictor()

# services/icd_predictor.py
icd_predictor_service = ICDPredictorService()
```

#### 3. Pydantic Schemas

All request/response validation uses Pydantic:

```python
# models/schemas.py
class MedDRARequest(BaseModel):
    patient_condition: str = Field(
        ..., min_length=3, max_length=10000
    )
    top_k: int = Field(default=5, ge=1, le=20)
```

---

## Adding New Features

### Example: Adding a New Prediction Service

**Step 1: Create Schema**

```python
# models/schemas.py

class NewFeatureRequest(BaseModel):
    """Request for new feature."""
    input_text: str = Field(..., min_length=5)
    option: bool = Field(default=True)

class NewFeatureResponse(BaseModel):
    """Response for new feature."""
    results: List[Dict]
    processing_time_ms: float
```

**Step 2: Create Service**

```python
# services/new_feature.py

from typing import List, Dict
import time

class NewFeatureService:
    def __init__(self):
        self.is_loaded = False
    
    def load(self):
        # Load models/data
        self.is_loaded = True
    
    def process(self, input_text: str, option: bool = True) -> Dict:
        start = time.time()
        
        # Process logic here
        results = []
        
        return {
            "results": results,
            "processing_time_ms": (time.time() - start) * 1000
        }

# Singleton
new_feature_service = NewFeatureService()
```

**Step 3: Create Router**

```python
# routers/new_feature.py

from fastapi import APIRouter, HTTPException
from app.models.schemas import NewFeatureRequest, NewFeatureResponse
from app.services.new_feature import new_feature_service

router = APIRouter(prefix="/new-feature", tags=["New Feature"])

@router.post("/process", response_model=NewFeatureResponse)
async def process(request: NewFeatureRequest):
    if not new_feature_service.is_loaded:
        new_feature_service.load()
    
    result = new_feature_service.process(
        input_text=request.input_text,
        option=request.option
    )
    return NewFeatureResponse(**result)
```

**Step 4: Register Router**

```python
# routers/__init__.py
from app.routers.new_feature import router as new_feature_router

__all__ = [..., "new_feature_router"]

# main.py
from app.routers import ..., new_feature_router

app.include_router(new_feature_router)
```

**Step 5: Add Tests**

```python
# tests/test_new_feature.py

class TestNewFeature:
    def test_process_endpoint(self, client):
        response = client.post("/new-feature/process", json={
            "input_text": "Test input"
        })
        assert response.status_code == 200
```

---

## Adding New Endpoints

### Quick Reference

```python
from fastapi import APIRouter, HTTPException, status, Query, Path

router = APIRouter(prefix="/endpoint", tags=["Tag"])

# POST endpoint
@router.post(
    "/action",
    response_model=ResponseSchema,
    responses={
        200: {"description": "Success"},
        400: {"model": ErrorResponse}
    },
    summary="Short description",
    description="Detailed description"
)
async def action(request: RequestSchema):
    pass

# GET endpoint with path parameter
@router.get("/{item_id}")
async def get_item(
    item_id: str = Path(..., description="Item ID")
):
    pass

# GET endpoint with query parameters
@router.get("/search")
async def search(
    q: str = Query(..., min_length=1),
    limit: int = Query(10, ge=1, le=100)
):
    pass
```

---

## Adding New ML Models

### Adding a Transformer Model

**Step 1: Create Model Class**

```python
# models/new_model.py

import torch
from transformers import AutoTokenizer, AutoModel

class NewTransformerModel:
    SUPPORTED_MODELS = {
        "default": "model-org/model-name",
        "alternative": "other-org/other-model"
    }
    
    def __init__(self, model_name: str = "default"):
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
    
    def load(self):
        model_path = self.SUPPORTED_MODELS[self.model_name]
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModel.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()
    
    @torch.no_grad()
    def encode(self, texts: List[str]) -> torch.Tensor:
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        )
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        outputs = self.model(**encoded)
        return outputs.last_hidden_state[:, 0, :]  # CLS token
```

**Step 2: Integrate Model**

```python
# services/my_service.py

from app.models.new_model import NewTransformerModel

class MyService:
    def __init__(self):
        self.model = NewTransformerModel()
    
    def load(self):
        self.model.load()
```

---

## Testing

### Test Structure

```
tests/
├── conftest.py          # Fixtures
├── test_health.py       # Health endpoints
├── test_predict.py      # ICD prediction
├── test_meddra.py       # MedDRA prediction
├── test_validate.py     # Validation
├── test_audit.py        # Audit risk
└── test_services.py     # Service unit tests
```

### Common Fixtures

```python
# conftest.py
import pytest
from fastapi.testclient import TestClient
from app.main import app

@pytest.fixture
def client():
    return TestClient(app)

@pytest.fixture
def sample_clinical_text():
    return "Patient with chest pain and shortness of breath."
```

### Writing Tests

```python
# test_meddra.py

class TestMedDRAEndpoints:
    def test_predict_success(self, client):
        response = client.post("/meddra/predict", json={
            "patient_condition": "Headache and nausea"
        })
        assert response.status_code in [200, 503]
        
        if response.status_code == 200:
            data = response.json()
            assert "predictions" in data
            assert "processing_time_ms" in data
    
    def test_predict_validation_error(self, client):
        response = client.post("/meddra/predict", json={
            "patient_condition": "ab"  # Too short
        })
        assert response.status_code == 422


class TestMedDRAService:
    def test_service_init(self):
        from app.services.meddra_predictor import MedDRATermPredictor
        
        predictor = MedDRATermPredictor()
        assert predictor.model_name == "pubmedbert"
    
    @pytest.mark.slow
    def test_full_prediction(self):
        # Mark slow tests
        pass
```

### Running Tests

```bash
# All tests
pytest tests/ -v

# Specific file
pytest tests/test_meddra.py -v

# With coverage
pytest tests/ --cov=app --cov-report=html

# Skip slow tests
pytest tests/ -m "not slow"

# Watch mode
ptw tests/ -- -v
```

---

## Debugging

### Logging

```python
from loguru import logger

# In your service
logger.info("Processing request")
logger.debug(f"Input: {request.dict()}")
logger.error(f"Failed: {error}")
```

### Debug Mode

```bash
# Enable debug logging
DEBUG=true LOG_LEVEL=DEBUG uvicorn app.main:app --reload
```

### Interactive Debugging

```python
# Add breakpoint in code
import pdb; pdb.set_trace()

# Or use VS Code debugger with launch.json:
{
    "name": "FastAPI",
    "type": "python",
    "request": "launch",
    "module": "uvicorn",
    "args": ["app.main:app", "--reload"]
}
```

### API Testing

```bash
# Use HTTPie
http POST :8000/meddra/predict patient_condition="headache"

# Or curl
curl -X POST http://localhost:8000/meddra/predict \
  -H "Content-Type: application/json" \
  -d '{"patient_condition": "headache"}'
```

---

## Code Style

### Python Style Guide

- Follow PEP 8
- Use Black for formatting
- Use isort for imports
- Type hints required

### Formatting

```bash
# Format code
black backend/

# Sort imports
isort backend/

# Type checking
mypy backend/app/
```

### Naming Conventions

| Type | Convention | Example |
|------|------------|---------|
| Classes | PascalCase | `MedDRATermPredictor` |
| Functions | snake_case | `predict_codes()` |
| Variables | snake_case | `patient_condition` |
| Constants | UPPER_SNAKE | `DEFAULT_MODEL` |
| Files | snake_case | `meddra_predictor.py` |

### Docstrings

```python
def predict(
    self,
    patient_condition: str,
    top_k: int = 5
) -> Dict[str, Any]:
    """
    Predict MedDRA terms for a patient condition.
    
    Args:
        patient_condition: Description of patient condition
        top_k: Number of top predictions to return
        
    Returns:
        Dictionary with predictions and metadata
        
    Raises:
        RuntimeError: If model not loaded
    """
    pass
```

---

## Performance Optimization

### Model Loading

```python
# Lazy loading - load on first request
def predict(self):
    if not self._is_loaded:
        self.load()
```

### Batch Processing

```python
# Process multiple items together
def batch_predict(self, texts: List[str]):
    embeddings = self._get_embeddings(texts)  # Single forward pass
    # Process all at once
```

### Caching

```python
from functools import lru_cache

@lru_cache(maxsize=1000)
def get_code_description(code: str) -> str:
    return lookup_code(code)
```

### Pre-computed Embeddings

```python
# Compute term embeddings once at startup
def _compute_term_embeddings(self):
    self.term_embeddings = self._get_embedding(term_texts)
    # Reuse for all predictions
```

### GPU Acceleration

```python
# Use GPU if available
self.device = "cuda" if torch.cuda.is_available() else "cpu"
self.model.to(self.device)

# Process on GPU
inputs = {k: v.to(self.device) for k, v in inputs.items()}
```

---

## Common Issues

### Model Download Fails

```python
# Add fallback
try:
    self.model = AutoModel.from_pretrained(model_path)
except Exception:
    logger.warning("Using fallback model")
    self.model = AutoModel.from_pretrained("fallback-model")
```

### Memory Issues

```python
# Use inference mode
with torch.inference_mode():
    outputs = self.model(**inputs)

# Clear cache
torch.cuda.empty_cache()
```

### Import Errors

```bash
# Check virtual environment
which python
pip list | grep transformers
```

---

## Contribution Workflow

1. Create feature branch: `git checkout -b feature/new-feature`
2. Make changes
3. Run tests: `pytest tests/ -v`
4. Format code: `black . && isort .`
5. Commit: `git commit -m "feat: add new feature"`
6. Push: `git push origin feature/new-feature`
7. Create pull request

### Commit Message Format

```
type: subject

body (optional)

footer (optional)
```

Types: `feat`, `fix`, `docs`, `style`, `refactor`, `test`, `chore`
