# Usage Examples

## Medical Coding Platform - Code Examples

This document provides practical examples for using all features of the Medical Coding Platform.

---

## Quick Start

### 1. Start the Server

```bash
# Using Docker
docker-compose up -d

# Or manually
cd backend
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

### 2. Verify Health

```python
import requests

response = requests.get("http://localhost:8000/health")
print(response.json())
# {"status": "healthy", "services": {...}}
```

---

## MedDRA Term Prediction

### Basic Prediction

```python
import requests

def predict_meddra(condition: str, top_k: int = 5):
    """Predict MedDRA terms for a patient condition."""
    response = requests.post(
        "http://localhost:8000/meddra/predict",
        json={
            "patient_condition": condition,
            "top_k": top_k,
            "threshold": 0.3,
            "include_hierarchy": True,
            "include_synonyms": True
        }
    )
    return response.json()

# Example
result = predict_meddra("Patient presenting with severe migraine headache")

for pred in result["predictions"]:
    print(f"""
    Term: {pred['llt_name']}
    Code: {pred['llt_code']}
    Confidence: {pred['confidence']:.1%}
    SOC: {pred['hierarchy']['soc_name']}
    """)
```

### Batch Processing

```python
def batch_predict_meddra(conditions: list):
    """Predict MedDRA terms for multiple conditions."""
    response = requests.post(
        "http://localhost:8000/meddra/predict/batch",
        json={
            "conditions": conditions,
            "top_k": 3
        }
    )
    return response.json()

# Process multiple conditions
conditions = [
    "Patient has persistent cough and fever",
    "Experiencing chest pain and shortness of breath",
    "Reports anxiety and insomnia"
]

results = batch_predict_meddra(conditions)

for i, result in enumerate(results["results"]):
    print(f"\nCondition {i+1}: {result['input']}")
    for pred in result["predictions"]:
        print(f"  - {pred['llt_name']}: {pred['confidence']:.1%}")
```

### Get MedDRA Hierarchy

```python
def get_meddra_hierarchy(pt_code: str):
    """Get full hierarchy for a preferred term."""
    response = requests.get(f"http://localhost:8000/meddra/hierarchy/{pt_code}")
    return response.json()

# Get hierarchy for "Headache" (PT code: 10019211)
hierarchy = get_meddra_hierarchy("10019211")
print(f"""
SOC:  {hierarchy['soc_name']} ({hierarchy['soc_code']})
HLGT: {hierarchy['hlgt_name']} ({hierarchy['hlgt_code']})
HLT:  {hierarchy['hlt_name']} ({hierarchy['hlt_code']})
PT:   {hierarchy['pt_name']} ({hierarchy['pt_code']})
""")
```

---

## ICD-10 Code Prediction

### Single Prediction

```python
def predict_icd10(clinical_note: str, top_k: int = 5):
    """Predict ICD-10 codes from clinical notes."""
    response = requests.post(
        "http://localhost:8000/predict/icd10",
        json={
            "clinical_note": clinical_note,
            "top_k": top_k
        }
    )
    return response.json()

# Example clinical note
note = """
Chief Complaint: Chest pain, shortness of breath
History: 65yo male with history of hypertension presents with 
substernal chest pain radiating to left arm, associated with 
diaphoresis and nausea. Duration 2 hours.
Assessment: Suspected acute myocardial infarction
"""

result = predict_icd10(note)

print("Predicted ICD-10 Codes:")
for pred in result["predictions"]:
    print(f"  {pred['code']}: {pred['description']} ({pred['confidence']:.1%})")
```

### CPT Code Prediction

```python
def predict_cpt(procedure_description: str):
    """Predict CPT codes for procedures."""
    response = requests.post(
        "http://localhost:8000/predict/cpt",
        json={"procedure_description": procedure_description}
    )
    return response.json()

# Example
result = predict_cpt("Bilateral knee MRI with contrast")
for pred in result["predictions"]:
    print(f"CPT {pred['code']}: {pred['description']}")
```

---

## Code Validation

### Validate ICD-10 Codes

```python
def validate_icd_codes(codes: list):
    """Validate ICD-10 codes against rules."""
    response = requests.post(
        "http://localhost:8000/validate/icd",
        json={"codes": codes}
    )
    return response.json()

# Validate a set of codes
codes = ["I21.3", "E11.9", "J18.9", "Z99.99"]  # One invalid code
result = validate_icd_codes(codes)

print("Validation Results:")
for code_result in result["results"]:
    status = "✓" if code_result["valid"] else "✗"
    print(f"  {status} {code_result['code']}: {code_result['message']}")
```

### Validate CPT Codes

```python
def validate_cpt_codes(codes: list):
    """Validate CPT codes against rules."""
    response = requests.post(
        "http://localhost:8000/validate/cpt",
        json={"codes": codes}
    )
    return response.json()

# Example
result = validate_cpt_codes(["99213", "99214", "73721"])
print("CPT Validation:", result["valid"])
```

### Validate Code Combination

```python
def validate_combination(icd_code: str, cpt_code: str):
    """Check if ICD and CPT code combination is valid."""
    response = requests.post(
        "http://localhost:8000/validate/combination",
        json={
            "icd_code": icd_code,
            "cpt_code": cpt_code
        }
    )
    return response.json()

# Example
result = validate_combination("M79.3", "20610")
if result["valid"]:
    print("Valid combination")
else:
    print(f"Invalid: {result['reason']}")
```

---

## Audit Trail

### Log an Event

```python
def log_audit_event(
    action: str,
    entity_type: str,
    entity_id: str,
    changes: dict = None
):
    """Log an audit event."""
    response = requests.post(
        "http://localhost:8000/audit/log",
        json={
            "action": action,
            "entity_type": entity_type,
            "entity_id": entity_id,
            "changes": changes,
            "user_id": "user123"
        }
    )
    return response.json()

# Log a code change
log_audit_event(
    action="CODE_MODIFIED",
    entity_type="icd10",
    entity_id="I21.3",
    changes={
        "old_description": "ST elevation (STEMI) myocardial infarction",
        "new_description": "Acute STEMI"
    }
)
```

### Query Audit Trail

```python
def get_audit_trail(
    entity_type: str = None,
    start_date: str = None,
    end_date: str = None,
    limit: int = 100
):
    """Query audit trail."""
    params = {"limit": limit}
    if entity_type:
        params["entity_type"] = entity_type
    if start_date:
        params["start_date"] = start_date
    if end_date:
        params["end_date"] = end_date
        
    response = requests.get(
        "http://localhost:8000/audit/trail",
        params=params
    )
    return response.json()

# Get recent ICD-10 changes
trail = get_audit_trail(entity_type="icd10", limit=10)
for entry in trail["entries"]:
    print(f"{entry['timestamp']}: {entry['action']} - {entry['entity_id']}")
```

---

## Risk Analysis

### Analyze Claim Risk

```python
def analyze_risk(
    patient_id: str,
    icd_codes: list,
    cpt_codes: list,
    claim_amount: float
):
    """Analyze risk for a claim."""
    response = requests.post(
        "http://localhost:8000/audit/risk",
        json={
            "patient_id": patient_id,
            "icd_codes": icd_codes,
            "cpt_codes": cpt_codes,
            "claim_amount": claim_amount
        }
    )
    return response.json()

# Example
result = analyze_risk(
    patient_id="P123456",
    icd_codes=["I21.3", "E11.9"],
    cpt_codes=["99214", "93000"],
    claim_amount=450.00
)

print(f"Risk Score: {result['risk_score']:.2f}")
print(f"Risk Level: {result['risk_level']}")
for flag in result.get("flags", []):
    print(f"  ⚠ {flag}")
```

---

## Complete Workflow Example

```python
"""
Complete example: Process a clinical note through the entire pipeline
"""
import requests

BASE_URL = "http://localhost:8000"

def process_clinical_note(note: str, patient_id: str):
    """Full pipeline processing of a clinical note."""
    
    results = {
        "patient_id": patient_id,
        "input_note": note[:100] + "...",
        "steps": []
    }
    
    # Step 1: Predict ICD-10 codes
    print("Step 1: Predicting ICD-10 codes...")
    icd_response = requests.post(
        f"{BASE_URL}/predict/icd10",
        json={"clinical_note": note, "top_k": 3}
    )
    icd_codes = [p["code"] for p in icd_response.json()["predictions"]]
    results["icd10_codes"] = icd_codes
    results["steps"].append({"step": "ICD-10 Prediction", "status": "complete"})
    
    # Step 2: Predict MedDRA terms
    print("Step 2: Predicting MedDRA terms...")
    meddra_response = requests.post(
        f"{BASE_URL}/meddra/predict",
        json={"patient_condition": note, "top_k": 3}
    )
    meddra_terms = [p["llt_name"] for p in meddra_response.json()["predictions"]]
    results["meddra_terms"] = meddra_terms
    results["steps"].append({"step": "MedDRA Prediction", "status": "complete"})
    
    # Step 3: Validate ICD codes
    print("Step 3: Validating codes...")
    validate_response = requests.post(
        f"{BASE_URL}/validate/icd",
        json={"codes": icd_codes}
    )
    validation = validate_response.json()
    results["validation"] = validation["valid"]
    results["steps"].append({"step": "Validation", "status": "complete"})
    
    # Step 4: Log audit event
    print("Step 4: Logging audit trail...")
    requests.post(
        f"{BASE_URL}/audit/log",
        json={
            "action": "CLINICAL_NOTE_PROCESSED",
            "entity_type": "clinical_note",
            "entity_id": patient_id,
            "changes": {
                "icd_codes": icd_codes,
                "meddra_terms": meddra_terms
            }
        }
    )
    results["steps"].append({"step": "Audit Log", "status": "complete"})
    
    return results


# Run the complete workflow
clinical_note = """
Patient: 65-year-old male
Chief Complaint: Severe headache and dizziness for past 3 days

History of Present Illness:
Patient reports sudden onset of severe headache with associated 
dizziness, nausea, and photophobia. No history of trauma. 
Blood pressure elevated at 180/110 mmHg.

Assessment: Hypertensive crisis with headache
Plan: Admit for observation, BP control
"""

results = process_clinical_note(clinical_note, "P789012")

print("\n" + "="*50)
print("PROCESSING RESULTS")
print("="*50)
print(f"Patient ID: {results['patient_id']}")
print(f"\nICD-10 Codes: {results['icd10_codes']}")
print(f"MedDRA Terms: {results['meddra_terms']}")
print(f"Validation: {'Passed' if results['validation'] else 'Failed'}")
print("\nProcessing Steps:")
for step in results['steps']:
    print(f"  ✓ {step['step']}: {step['status']}")
```

---

## JavaScript/TypeScript Examples

### Fetch API

```typescript
interface MedDRARequest {
  patient_condition: string;
  top_k?: number;
  threshold?: number;
  include_hierarchy?: boolean;
}

interface MedDRAPrediction {
  llt_code: string;
  llt_name: string;
  confidence: number;
  hierarchy?: {
    soc_name: string;
    hlgt_name: string;
    hlt_name: string;
    pt_name: string;
  };
}

async function predictMedDRA(request: MedDRARequest): Promise<MedDRAPrediction[]> {
  const response = await fetch("http://localhost:8000/meddra/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(request)
  });
  
  const data = await response.json();
  return data.predictions;
}

// Usage
const predictions = await predictMedDRA({
  patient_condition: "chest pain and difficulty breathing",
  top_k: 5
});

predictions.forEach(p => {
  console.log(`${p.llt_name}: ${(p.confidence * 100).toFixed(1)}%`);
});
```

---

## cURL Examples

### Health Check
```bash
curl http://localhost:8000/health
```

### MedDRA Prediction
```bash
curl -X POST http://localhost:8000/meddra/predict \
  -H "Content-Type: application/json" \
  -d '{"patient_condition": "severe headache", "top_k": 3}'
```

### ICD-10 Prediction
```bash
curl -X POST http://localhost:8000/predict/icd10 \
  -H "Content-Type: application/json" \
  -d '{"clinical_note": "Patient with diabetes type 2", "top_k": 5}'
```

### Code Validation
```bash
curl -X POST http://localhost:8000/validate/icd \
  -H "Content-Type: application/json" \
  -d '{"codes": ["I21.3", "E11.9"]}'
```

### Get Audit Trail
```bash
curl "http://localhost:8000/audit/trail?limit=10&entity_type=icd10"
```

---

## Error Handling

```python
import requests
from requests.exceptions import RequestException

def safe_predict(condition: str):
    """Example with proper error handling."""
    try:
        response = requests.post(
            "http://localhost:8000/meddra/predict",
            json={"patient_condition": condition},
            timeout=30
        )
        response.raise_for_status()
        return {"success": True, "data": response.json()}
        
    except requests.Timeout:
        return {"success": False, "error": "Request timed out"}
        
    except requests.ConnectionError:
        return {"success": False, "error": "Cannot connect to server"}
        
    except requests.HTTPError as e:
        if e.response.status_code == 400:
            return {"success": False, "error": "Invalid input"}
        elif e.response.status_code == 422:
            return {"success": False, "error": "Validation error", 
                    "details": e.response.json()}
        elif e.response.status_code == 500:
            return {"success": False, "error": "Server error"}
        else:
            return {"success": False, "error": str(e)}
            
    except RequestException as e:
        return {"success": False, "error": f"Request failed: {e}"}

# Usage
result = safe_predict("headache and nausea")
if result["success"]:
    print("Predictions:", result["data"]["predictions"])
else:
    print("Error:", result["error"])
```

---

## SDK Wrapper (Optional)

```python
"""
Optional: Create a simple SDK wrapper for cleaner code.
"""
import requests
from dataclasses import dataclass
from typing import List, Optional

@dataclass
class MedDRAPrediction:
    llt_code: str
    llt_name: str
    confidence: float
    hierarchy: dict = None

class MedicalCodingClient:
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url
        self.session = requests.Session()
    
    def health_check(self) -> bool:
        response = self.session.get(f"{self.base_url}/health")
        return response.ok
    
    def predict_meddra(
        self, 
        condition: str, 
        top_k: int = 5
    ) -> List[MedDRAPrediction]:
        response = self.session.post(
            f"{self.base_url}/meddra/predict",
            json={"patient_condition": condition, "top_k": top_k}
        )
        response.raise_for_status()
        
        return [
            MedDRAPrediction(
                llt_code=p["llt_code"],
                llt_name=p["llt_name"],
                confidence=p["confidence"],
                hierarchy=p.get("hierarchy")
            )
            for p in response.json()["predictions"]
        ]
    
    def predict_icd10(self, note: str, top_k: int = 5) -> List[dict]:
        response = self.session.post(
            f"{self.base_url}/predict/icd10",
            json={"clinical_note": note, "top_k": top_k}
        )
        response.raise_for_status()
        return response.json()["predictions"]

# Usage
client = MedicalCodingClient()

if client.health_check():
    predictions = client.predict_meddra("chest pain")
    for p in predictions:
        print(f"{p.llt_name}: {p.confidence:.1%}")
```
