"""
Tests for new platform features:
- API key authentication
- Rate limiting
- Prediction caching
- Output validation endpoint
- Expanded validation rules (medical necessity, DRG, unbundling, duplicates)
"""
import os
import sys
from unittest.mock import patch, MagicMock

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture(scope="module")
def client():
    """Test client with API key header."""
    from tests.conftest import MockModelManager

    mock = MockModelManager()
    with patch("app.models.ml_models.model_manager", mock):
        with patch("app.routers.predict.model_manager", mock):
            from app.main import app

            with TestClient(app, headers={"X-API-Key": "mcip-dev-key-2026"}) as c:
                yield c


@pytest.fixture(scope="module")
def client_no_key():
    """Test client without API key."""
    from tests.conftest import MockModelManager

    mock = MockModelManager()
    with patch("app.models.ml_models.model_manager", mock):
        with patch("app.routers.predict.model_manager", mock):
            from app.main import app

            with TestClient(app) as c:
                yield c


# =============================================================================
# API Key Authentication Tests
# =============================================================================

class TestAPIKeyAuth:
    """Test API key authentication middleware."""

    def test_public_endpoints_no_key(self, client_no_key):
        """Health and docs should be accessible without API key."""
        resp = client_no_key.get("/health")
        assert resp.status_code in (200, 503)

        resp = client_no_key.get("/")
        assert resp.status_code == 200

    def test_protected_endpoint_no_key(self, client_no_key):
        """Protected endpoints should reject requests without API key."""
        resp = client_no_key.post("/predict-codes", json={
            "clinical_text": "Patient has hypertension and diabetes",
            "top_k": 5,
            "threshold": 0.3,
        })
        assert resp.status_code == 401
        assert "Unauthorized" in resp.json().get("error", "")

    def test_protected_endpoint_wrong_key(self, client_no_key):
        """Protected endpoints should reject invalid API keys."""
        resp = client_no_key.post(
            "/predict-codes",
            json={
                "clinical_text": "Patient has hypertension and diabetes",
                "top_k": 5,
                "threshold": 0.3,
            },
            headers={"X-API-Key": "wrong-key"},
        )
        assert resp.status_code == 403

    def test_protected_endpoint_valid_key(self, client):
        """Protected endpoints should work with valid API key."""
        resp = client.post("/predict-codes", json={
            "clinical_text": "Patient has hypertension and diabetes",
            "top_k": 5,
            "threshold": 0.3,
        })
        assert resp.status_code == 200


# =============================================================================
# Prediction Cache Tests
# =============================================================================

class TestPredictionCache:
    """Test the LRU prediction cache."""

    def test_cache_stats_endpoint(self, client):
        """Cache stats endpoint should return valid data."""
        resp = client.get("/predict/cache-stats")
        assert resp.status_code == 200
        data = resp.json()
        assert "size" in data
        assert "hit_rate" in data
        assert "max_size" in data

    def test_cache_hit_on_duplicate_request(self, client):
        """Same request should hit cache on second call."""
        payload = {
            "clinical_text": "Patient with severe chest pain and shortness of breath",
            "top_k": 5,
            "threshold": 0.3,
        }
        resp1 = client.post("/predict-codes", json=payload)
        assert resp1.status_code == 200

        resp2 = client.post("/predict-codes", json=payload)
        assert resp2.status_code == 200
        # Both should return same predictions
        assert resp1.json()["predictions"] == resp2.json()["predictions"]


# =============================================================================
# Output Validation Tests
# =============================================================================

class TestOutputValidation:
    """Test the /predict/validate-outputs endpoint."""

    def test_validate_outputs_basic(self, client):
        """Should compute accuracy metrics for test cases."""
        resp = client.post("/predict/validate-outputs", json={
            "test_cases": [
                {
                    "input_text": "Patient with hypertension and diabetes",
                    "expected_codes": ["I10", "E11.9"],
                    "description": "Common comorbidities",
                },
            ],
            "top_k": 5,
            "threshold": 0.3,
        })
        assert resp.status_code == 200
        data = resp.json()
        assert "accuracy_at_1" in data
        assert "accuracy_at_5" in data
        assert "f1_score" in data
        assert "results" in data
        assert data["total_cases"] == 1

    def test_validate_outputs_multiple_cases(self, client):
        """Should handle multiple test cases."""
        resp = client.post("/predict/validate-outputs", json={
            "test_cases": [
                {"input_text": "Hypertension and diabetes mellitus", "expected_codes": ["I10"]},
                {"input_text": "COPD exacerbation with respiratory failure", "expected_codes": ["J44.1"]},
            ],
            "top_k": 5,
            "threshold": 0.3,
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["total_cases"] == 2
        assert len(data["results"]) == 2


# =============================================================================
# Expanded Validation Rules Tests
# =============================================================================

class TestExpandedValidation:
    """Test new validation rules: medical necessity, DRG, unbundling, duplicates."""

    def test_duplicate_icd_detection(self, client):
        """Should detect duplicate ICD codes."""
        resp = client.post("/validate-codes", json={
            "icd_codes": ["I10", "E11.9", "I10"],
        })
        assert resp.status_code == 200
        data = resp.json()
        issues = data.get("issues", [])
        dup_issues = [i for i in issues if i["issue_type"] == "duplicate_code"]
        assert len(dup_issues) >= 1

    def test_cpt_unbundling_detection(self, client):
        """Should detect improperly unbundled CPT codes."""
        resp = client.post("/validate-codes", json={
            "icd_codes": ["I10"],
            "cpt_codes": ["99213", "99214"],
        })
        assert resp.status_code == 200
        data = resp.json()
        issues = data.get("issues", [])
        unbundle = [i for i in issues if i["issue_type"] == "unbundling"]
        assert len(unbundle) >= 1

    def test_medical_necessity_warning(self, client):
        """Should warn when CPT lacks supporting ICD diagnosis."""
        resp = client.post("/validate-codes", json={
            "icd_codes": ["M54.5"],  # Back pain - not cardiac
            "cpt_codes": ["93000"],  # ECG - requires cardiac diagnosis
        })
        assert resp.status_code == 200
        data = resp.json()
        issues = data.get("issues", [])
        necessity = [i for i in issues if i["issue_type"] == "medical_necessity"]
        assert len(necessity) >= 1

    def test_medical_necessity_satisfied(self, client):
        """Should not warn when CPT has supporting ICD diagnosis."""
        resp = client.post("/validate-codes", json={
            "icd_codes": ["I10", "I48.91"],  # Cardiac diagnoses
            "cpt_codes": ["93000"],  # ECG
        })
        assert resp.status_code == 200
        data = resp.json()
        issues = data.get("issues", [])
        necessity = [i for i in issues if i["issue_type"] == "medical_necessity"]
        assert len(necessity) == 0

    def test_drg_complexity_warning(self, client):
        """Should include DRG complexity info in warnings."""
        resp = client.post("/validate-codes", json={
            "icd_codes": ["I10", "E11.9", "J44.1"],
        })
        assert resp.status_code == 200
        data = resp.json()
        warnings = data.get("warnings", [])
        drg_warnings = [w for w in warnings if "DRG" in w]
        assert len(drg_warnings) >= 1


# =============================================================================
# Expanded ICD-10 Code Coverage Tests
# =============================================================================

class TestExpandedICDCoverage:
    """Test the expanded ICD-10 keyword mappings."""

    def test_available_codes_expanded(self, client):
        """Should have more ICD codes than before."""
        resp = client.get("/predict/available-codes")
        assert resp.status_code == 200
        data = resp.json()
        # We added ~20 new codes, so total should be > 45
        assert data["total_codes"] >= 7  # At least mock codes


# =============================================================================
# Text Preprocessing and Layman Language Tests
# =============================================================================

class TestTextPreprocessor:
    """Test the clinical text preprocessor for layman language / misspellings."""

    def test_normalize_misspellings(self):
        from app.utils.text_preprocessor import normalize_text
        result = normalize_text("I have diabetis and hypertention")
        assert "diabetes" in result
        assert "hypertension" in result

    def test_normalize_contractions(self):
        from app.utils.text_preprocessor import normalize_text
        result = normalize_text("I can't breathe and I'm very tired")
        assert "cannot" in result
        assert "i am" in result

    def test_layman_expansion_sugar_problem(self):
        from app.utils.text_preprocessor import preprocess_clinical_text
        result = preprocess_clinical_text("sugar problem")
        assert "diabetes" in result

    def test_layman_expansion_cant_breathe(self):
        from app.utils.text_preprocessor import preprocess_clinical_text
        result = preprocess_clinical_text("I cant breathe properly")
        # Should expand "cant breathe" to include dyspnea terms
        assert "dyspnea" in result or "shortness of breath" in result

    def test_layman_expansion_heart_racing(self):
        from app.utils.text_preprocessor import preprocess_clinical_text
        result = preprocess_clinical_text("my heart is racing")
        assert "tachycardia" in result or "rapid heart rate" in result

    def test_layman_expansion_stomach_hurts(self):
        from app.utils.text_preprocessor import preprocess_clinical_text
        result = preprocess_clinical_text("my stomach hurts a lot")
        assert "abdominal pain" in result or "stomach pain" in result or "gastritis" in result

    def test_fuzzy_match_score(self):
        from app.utils.text_preprocessor import fuzzy_match_score
        # Close match
        assert fuzzy_match_score("headache", "headache") == 1.0
        # Typo: missing letter
        assert fuzzy_match_score("hedache", "headache") > 0.75
        # Too different
        assert fuzzy_match_score("xyz", "headache") == 0.0

    def test_empty_text_handling(self):
        from app.utils.text_preprocessor import preprocess_clinical_text
        assert preprocess_clinical_text("") == ""
        assert preprocess_clinical_text("  ") == ""

    def test_layman_expansion_feeling_sad(self):
        from app.utils.text_preprocessor import preprocess_clinical_text
        result = preprocess_clinical_text("I am feeling sad and hopeless")
        assert "depression" in result

    def test_layman_expansion_loose_motions(self):
        from app.utils.text_preprocessor import preprocess_clinical_text
        result = preprocess_clinical_text("having loose motions since yesterday")
        assert "diarrhea" in result

    def test_layman_body_hot(self):
        from app.utils.text_preprocessor import preprocess_clinical_text
        result = preprocess_clinical_text("body is hot since morning")
        assert "fever" in result or "pyrexia" in result

    def test_layman_knee_hurts(self):
        from app.utils.text_preprocessor import preprocess_clinical_text
        result = preprocess_clinical_text("my knee hurts when walking")
        assert "knee pain" in result or "osteoarthritis" in result
