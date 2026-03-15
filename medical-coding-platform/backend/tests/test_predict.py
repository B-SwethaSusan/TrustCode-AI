"""
Tests for ICD-10 code prediction endpoints.
"""
import pytest
from fastapi.testclient import TestClient

from tests.conftest import assert_valid_prediction_response


class TestPredictCodesEndpoint:
    """Test suite for the /predict-codes endpoint."""
    
    def test_predict_codes_success(
        self, 
        client: TestClient, 
        sample_prediction_request: dict
    ):
        """Test successful code prediction with valid clinical text."""
        response = client.post("/predict-codes", json=sample_prediction_request)
        
        assert response.status_code == 200
        data = response.json()
        assert_valid_prediction_response(data)
        assert len(data["predictions"]) <= sample_prediction_request["top_k"]
    
    def test_predict_codes_minimal_request(self, client: TestClient):
        """Test prediction with minimal required fields."""
        request = {
            "clinical_text": "Patient presents with severe headache and nausea lasting 3 days."
        }
        
        response = client.post("/predict-codes", json=request)
        
        assert response.status_code == 200
        data = response.json()
        assert_valid_prediction_response(data)
        # Default top_k is 10
        assert len(data["predictions"]) <= 10
    
    def test_predict_codes_with_attention(
        self, 
        client: TestClient, 
        sample_clinical_text: str
    ):
        """Test prediction with attention weights enabled."""
        request = {
            "clinical_text": sample_clinical_text,
            "include_attention": True
        }
        
        response = client.post("/predict-codes", json=request)
        
        assert response.status_code == 200
        data = response.json()
        # Attention highlights may be present when model supports it
        if data.get("text_highlights"):
            assert isinstance(data["text_highlights"], list)
    
    def test_predict_codes_custom_threshold(
        self, 
        client: TestClient, 
        sample_clinical_text: str
    ):
        """Test prediction with custom confidence threshold."""
        request = {
            "clinical_text": sample_clinical_text,
            "threshold": 0.8,  # High threshold
            "top_k": 10
        }
        
        response = client.post("/predict-codes", json=request)
        
        assert response.status_code == 200
        data = response.json()
        # All predictions should be above threshold
        for pred in data["predictions"]:
            assert pred["confidence"] >= 0.8
    
    def test_predict_codes_top_k_limit(
        self, 
        client: TestClient, 
        sample_clinical_text: str
    ):
        """Test that predictions respect top_k limit."""
        request = {
            "clinical_text": sample_clinical_text,
            "top_k": 2
        }
        
        response = client.post("/predict-codes", json=request)
        
        assert response.status_code == 200
        data = response.json()
        assert len(data["predictions"]) <= 2
    
    def test_predict_codes_processing_time(
        self, 
        client: TestClient, 
        sample_prediction_request: dict
    ):
        """Test that processing time is returned."""
        response = client.post("/predict-codes", json=sample_prediction_request)
        
        assert response.status_code == 200
        data = response.json()
        assert "processing_time_ms" in data
        assert data["processing_time_ms"] >= 0


class TestPredictCodesValidation:
    """Test input validation for the /predict-codes endpoint."""
    
    def test_predict_codes_text_too_short(self, client: TestClient):
        """Test rejection of text that's too short."""
        request = {
            "clinical_text": "Short"  # Less than 10 characters
        }
        
        response = client.post("/predict-codes", json=request)
        
        assert response.status_code == 422  # Validation error
    
    def test_predict_codes_missing_text(self, client: TestClient):
        """Test rejection of request without clinical_text."""
        request = {
            "top_k": 5
        }
        
        response = client.post("/predict-codes", json=request)
        
        assert response.status_code == 422
    
    def test_predict_codes_invalid_top_k(self, client: TestClient):
        """Test rejection of invalid top_k values."""
        # top_k too high
        response = client.post("/predict-codes", json={
            "clinical_text": "Patient presents with chest pain and difficulty breathing.",
            "top_k": 100  # Max is 50
        })
        assert response.status_code == 422
        
        # top_k too low
        response = client.post("/predict-codes", json={
            "clinical_text": "Patient presents with chest pain and difficulty breathing.",
            "top_k": 0  # Min is 1
        })
        assert response.status_code == 422
    
    def test_predict_codes_invalid_threshold(self, client: TestClient):
        """Test rejection of invalid threshold values."""
        # Threshold too high
        response = client.post("/predict-codes", json={
            "clinical_text": "Patient presents with chest pain and difficulty breathing.",
            "threshold": 1.5  # Max is 1.0
        })
        assert response.status_code == 422
        
        # Threshold negative
        response = client.post("/predict-codes", json={
            "clinical_text": "Patient presents with chest pain and difficulty breathing.",
            "threshold": -0.1  # Min is 0.0
        })
        assert response.status_code == 422


@pytest.mark.skip(reason="Requires app restart with mock - covered by integration tests")
class TestPredictCodesModelNotLoaded:
    """Test behavior when model is not loaded.
    
    Note: These tests require mocking at app startup which is complex
    due to FastAPI's lifespan manager. The 503 response is tested
    in integration/E2E tests with actual deployment scenarios.
    """
    
    def test_predict_codes_model_unavailable(
        self, 
        client: TestClient, 
        sample_clinical_text: str
    ):
        """Test appropriate error when model is not loaded."""
        # This test validates the endpoint would return 503 if model not loaded
        # In the current test setup, the mock model is always loaded
        pass


class TestPredictCodesContentTypes:
    """Test various clinical note content types."""
    
    def test_predict_emergency_note(self, client: TestClient):
        """Test prediction with emergency medicine note."""
        request = {
            "clinical_text": """
            Emergency Department Note
            Chief Complaint: Chest pain, SOB
            HPI: 58 yo male presents with acute onset chest pain radiating to left arm.
            Associated with diaphoresis and dyspnea. Pain 8/10, started 2 hours ago.
            Vitals: BP 180/100, HR 98, RR 22, O2 94% RA
            Assessment: Rule out ACS, possible NSTEMI
            """
        }
        
        response = client.post("/predict-codes", json=request)
        
        assert response.status_code == 200
        assert_valid_prediction_response(response.json())
    
    def test_predict_progress_note(self, client: TestClient):
        """Test prediction with progress note."""
        request = {
            "clinical_text": """
            Progress Note - Day 3
            67 yo female with CHF exacerbation, CKD stage 4, and type 2 DM.
            Overnight: Patient remained stable, no acute distress.
            I/O: 1200/2100, weight down 1.5 kg from admission.
            Labs: BNP trending down, creatinine stable at 2.8.
            Plan: Continue diuresis, cardiology following.
            """
        }
        
        response = client.post("/predict-codes", json=request)
        
        assert response.status_code == 200
        assert_valid_prediction_response(response.json())
    
    def test_predict_surgical_note(self, client: TestClient):
        """Test prediction with surgical procedure note."""
        request = {
            "clinical_text": """
            Operative Report
            Procedure: Laparoscopic cholecystectomy
            Diagnosis: Acute cholecystitis with cholelithiasis
            Findings: Gallbladder with wall thickening and multiple stones.
            Mildly inflamed. No bile leak. Specimen sent to pathology.
            EBL: 20 mL. Patient tolerated procedure well.
            """
        }
        
        response = client.post("/predict-codes", json=request)
        
        assert response.status_code == 200
        assert_valid_prediction_response(response.json())
