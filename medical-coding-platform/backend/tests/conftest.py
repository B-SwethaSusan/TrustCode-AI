"""
Pytest configuration and fixtures for medical coding platform tests.
"""
import os
import sys
from typing import Generator, Dict, Any
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# =============================================================================
# Mock Model Manager
# =============================================================================

class MockModelManager:
    """Mock model manager for testing without loading actual ML models."""
    
    def __init__(self):
        self._is_loaded = True
        self.code_descriptions = {
            "I10": "Essential (primary) hypertension",
            "E11.9": "Type 2 diabetes mellitus without complications",
            "J44.1": "Chronic obstructive pulmonary disease with acute exacerbation",
            "I50.9": "Heart failure, unspecified",
            "R06.02": "Shortness of breath",
            "I20.9": "Angina pectoris, unspecified",
            "N18.6": "End stage renal disease",
        }
        self.code_to_idx = {code: i for i, code in enumerate(self.code_descriptions.keys())}
        self.idx_to_code = {i: code for code, i in self.code_to_idx.items()}
    
    @property
    def is_loaded(self) -> bool:
        return self._is_loaded
    
    def load_model(self) -> bool:
        return True
    
    def get_num_labels(self) -> int:
        return len(self.code_descriptions)
    
    def predict(
        self,
        text: str,
        top_k: int = 10,
        threshold: float = 0.3,
        return_attention: bool = False
    ) -> tuple:
        """Return mock predictions."""
        predictions = [
            {"code": "I10", "description": "Essential (primary) hypertension", "confidence": 0.92, "category": "Circulatory"},
            {"code": "E11.9", "description": "Type 2 diabetes mellitus without complications", "confidence": 0.85, "category": "Endocrine"},
            {"code": "J44.1", "description": "COPD with acute exacerbation", "confidence": 0.78, "category": "Respiratory"},
        ]
        
        # Filter by threshold and limit to top_k
        filtered_predictions = [p for p in predictions if p["confidence"] >= threshold][:top_k]
        
        attention_highlights = None
        if return_attention:
            attention_highlights = [
                {"text": "hypertension", "start": 20, "end": 32, "weight": 0.85},
                {"text": "diabetes", "start": 45, "end": 53, "weight": 0.78},
            ]
        
        return filtered_predictions, attention_highlights

    def get_all_codes(self) -> list:
        """Return all available ICD codes."""
        return list(self.code_descriptions.keys())


# =============================================================================
# Application Fixtures
# =============================================================================

@pytest.fixture(scope="session")
def mock_model_manager() -> MockModelManager:
    """Create a mock model manager for the test session."""
    return MockModelManager()


@pytest.fixture(scope="module")
def client(mock_model_manager: MockModelManager) -> Generator[TestClient, None, None]:
    """
    Create a test client with mocked model manager.
    
    This fixture patches the model manager before importing the app
    to ensure all references use the mock.
    """
    with patch("app.models.ml_models.model_manager", mock_model_manager):
        with patch("app.routers.predict.model_manager", mock_model_manager):
            # Import app after patching
            from app.main import app
            
            with TestClient(app, headers={"X-API-Key": "mcip-dev-key-2026"}) as test_client:
                yield test_client


# =============================================================================
# Sample Data Fixtures
# =============================================================================

@pytest.fixture
def sample_clinical_text() -> str:
    """Sample clinical note for testing predictions."""
    return """
    Patient is a 65-year-old male presenting with chest pain and shortness of breath.
    Medical history includes hypertension, type 2 diabetes, and COPD.
    Physical exam reveals elevated blood pressure at 160/95.
    Assessment: Acute exacerbation of COPD with underlying cardiovascular disease.
    Plan: Admit for observation, start nebulizer treatments, and adjust medications.
    """


@pytest.fixture
def sample_short_text() -> str:
    """Short clinical text that should fail validation."""
    return "Short"


@pytest.fixture
def sample_icd_codes() -> list:
    """Sample ICD-10 codes for validation testing."""
    return ["I10", "E11.9", "J44.1"]


@pytest.fixture
def sample_cpt_codes() -> list:
    """Sample CPT codes for validation testing."""
    return ["99213", "93000"]


@pytest.fixture
def sample_prediction_request(sample_clinical_text: str) -> Dict[str, Any]:
    """Sample prediction request payload."""
    return {
        "clinical_text": sample_clinical_text,
        "top_k": 5,
        "threshold": 0.3,
        "include_attention": True
    }


@pytest.fixture
def sample_validation_request(sample_icd_codes: list, sample_cpt_codes: list) -> Dict[str, Any]:
    """Sample validation request payload."""
    return {
        "icd_codes": sample_icd_codes,
        "cpt_codes": sample_cpt_codes,
        "patient_age": 65,
        "patient_gender": "M"
    }


@pytest.fixture
def sample_audit_request(sample_icd_codes: list, sample_cpt_codes: list) -> Dict[str, Any]:
    """Sample audit risk request payload."""
    return {
        "icd_codes": sample_icd_codes,
        "cpt_codes": sample_cpt_codes,
        "claim_amount": 450.00,
        "provider_specialty": "cardiology",
        "patient_age": 65,
        "length_of_stay": 3
    }


# =============================================================================
# Edge Case Fixtures
# =============================================================================

@pytest.fixture
def invalid_icd_codes() -> list:
    """Invalid ICD-10 codes for testing error handling."""
    return ["INVALID", "123", "XX99.99", ""]


@pytest.fixture
def gender_specific_codes_male() -> list:
    """Male-only ICD-10 codes."""
    return ["N40.0", "C61"]  # Prostate conditions


@pytest.fixture
def gender_specific_codes_female() -> list:
    """Female-only ICD-10 codes."""
    return ["O80", "C56"]  # Pregnancy and ovarian conditions


@pytest.fixture
def mutually_exclusive_codes() -> list:
    """Mutually exclusive ICD-10 codes that shouldn't be coded together."""
    return ["E10.9", "E11.9"]  # Type 1 and Type 2 diabetes


# =============================================================================
# Utility Functions
# =============================================================================

def assert_valid_prediction_response(response_json: Dict[str, Any]) -> None:
    """Assert that a prediction response has the expected structure."""
    assert "predictions" in response_json
    assert "processing_time_ms" in response_json
    assert "model_version" in response_json
    assert isinstance(response_json["predictions"], list)
    
    for prediction in response_json["predictions"]:
        assert "code" in prediction
        assert "confidence" in prediction
        assert 0.0 <= prediction["confidence"] <= 1.0


def assert_valid_validation_response(response_json: Dict[str, Any]) -> None:
    """Assert that a validation response has the expected structure."""
    assert "is_valid" in response_json
    assert "issues" in response_json
    assert "valid_codes" in response_json
    assert "invalid_codes" in response_json


def assert_valid_audit_response(response_json: Dict[str, Any]) -> None:
    """Assert that an audit risk response has the expected structure."""
    assert "risk_score" in response_json
    assert "risk_level" in response_json
    assert "anomaly_detected" in response_json
    assert "risk_factors" in response_json
    assert "recommendations" in response_json
    assert 0.0 <= response_json["risk_score"] <= 1.0
