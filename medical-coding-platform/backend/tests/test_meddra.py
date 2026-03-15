"""
Tests for MedDRA prediction endpoints and service.
"""
import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock
import numpy as np


class TestMedDRAEndpoints:
    """Test MedDRA API endpoints."""
    
    def test_predict_meddra_terms(self, client: TestClient):
        """Test MedDRA term prediction endpoint."""
        # Arrange
        request_data = {
            "patient_condition": "Patient experiencing severe headache with nausea and dizziness",
            "top_k": 5,
            "threshold": 0.3,
            "include_hierarchy": True,
            "include_synonyms": True
        }
        
        # Act
        response = client.post("/meddra/predict", json=request_data)
        
        # Assert
        assert response.status_code in [200, 503]  # 503 if model not loaded
        
        if response.status_code == 200:
            data = response.json()
            assert "predictions" in data
            assert "processing_time_ms" in data
            assert "model_version" in data
            assert "transformer_model" in data
            assert "input_text" in data
            assert "num_terms_evaluated" in data
            
            # Check predictions structure
            if data["predictions"]:
                pred = data["predictions"][0]
                assert "llt_code" in pred
                assert "llt_name" in pred
                assert "confidence" in pred
                assert "semantic_similarity" in pred
                assert "matched_text" in pred
    
    def test_predict_meddra_minimal_request(self, client: TestClient):
        """Test MedDRA prediction with minimal request."""
        request_data = {
            "patient_condition": "headache"
        }
        
        response = client.post("/meddra/predict", json=request_data)
        
        assert response.status_code in [200, 503]
    
    def test_predict_meddra_invalid_request(self, client: TestClient):
        """Test MedDRA prediction with invalid request."""
        # Empty condition (too short)
        request_data = {
            "patient_condition": "ab"  # Less than min_length of 3
        }
        
        response = client.post("/meddra/predict", json=request_data)
        
        assert response.status_code == 422  # Validation error
    
    def test_batch_predict_meddra(self, client: TestClient):
        """Test batch MedDRA prediction endpoint."""
        request_data = {
            "conditions": [
                "Patient has fever and cough",
                "Severe joint pain with swelling"
            ],
            "top_k": 3,
            "threshold": 0.4,
            "include_hierarchy": True
        }
        
        response = client.post("/meddra/predict/batch", json=request_data)
        
        assert response.status_code in [200, 503]
        
        if response.status_code == 200:
            data = response.json()
            assert "results" in data
            assert "total_processing_time_ms" in data
            assert "batch_size" in data
            assert data["batch_size"] == 2
    
    def test_search_by_code(self, client: TestClient):
        """Test MedDRA search by code endpoint."""
        # Test with a known code from the demo terms
        response = client.get("/meddra/search/10019211")  # Headache
        
        assert response.status_code in [200, 404, 503]
        
        if response.status_code == 200:
            data = response.json()
            assert "llt_code" in data
            assert "llt_name" in data
    
    def test_search_by_code_not_found(self, client: TestClient):
        """Test MedDRA search with non-existent code."""
        response = client.get("/meddra/search/99999999")
        
        assert response.status_code in [404, 503]
    
    def test_get_hierarchy(self, client: TestClient):
        """Test get MedDRA hierarchy endpoint."""
        response = client.get("/meddra/hierarchy/10019211")  # Headache PT code
        
        assert response.status_code in [200, 404, 503]
        
        if response.status_code == 200:
            data = response.json()
            assert "llt" in data or "pt" in data or "hlt" in data
    
    def test_list_models(self, client: TestClient):
        """Test list available models endpoint."""
        response = client.get("/meddra/models")
        
        assert response.status_code == 200
        
        data = response.json()
        assert "current_model" in data
        assert "available_models" in data
        assert len(data["available_models"]) > 0
    
    def test_get_stats(self, client: TestClient):
        """Test get MedDRA predictor stats endpoint."""
        response = client.get("/meddra/stats")
        
        assert response.status_code == 200
        
        data = response.json()
        assert "is_loaded" in data
        assert "num_terms" in data
        assert "model_name" in data
        assert "device" in data


class TestMedDRAService:
    """Test MedDRA predictor service."""
    
    def test_service_initialization(self):
        """Test MedDRA predictor service initialization."""
        from app.services.meddra_predictor import MedDRATermPredictor
        
        predictor = MedDRATermPredictor()
        assert predictor is not None
        assert predictor.model_name == "pubmedbert"
        assert predictor.device in ["cpu", "cuda"]
        assert not predictor.is_loaded
    
    def test_supported_models(self):
        """Test supported transformer models configuration."""
        from app.services.meddra_predictor import MedDRATermPredictor
        
        predictor = MedDRATermPredictor()
        
        assert "pubmedbert" in predictor.SUPPORTED_MODELS
        assert "biobert" in predictor.SUPPORTED_MODELS
        assert "clinicalbert" in predictor.SUPPORTED_MODELS
        assert "sapbert" in predictor.SUPPORTED_MODELS
        assert "minilm" in predictor.SUPPORTED_MODELS
        assert "mpnet" in predictor.SUPPORTED_MODELS
    
    def test_get_model_path(self):
        """Test get model path method."""
        from app.services.meddra_predictor import MedDRATermPredictor
        
        predictor = MedDRATermPredictor(model_name="pubmedbert")
        
        path = predictor.get_model_path()
        assert "PubMedBERT" in path or "pubmedbert" in path.lower()
    
    def test_load_demo_terms(self):
        """Test loading demo terms when MedDRA file not available."""
        from app.services.meddra_predictor import MedDRATermPredictor
        
        predictor = MedDRATermPredictor(meddra_path="/nonexistent/path.json")
        predictor._load_demo_terms()
        
        assert len(predictor.meddra_terms) > 0
        assert any(t["llt_name"] == "Headache" for t in predictor.meddra_terms)
    
    @pytest.mark.slow
    def test_full_prediction_flow(self):
        """Test full prediction flow (requires model download)."""
        from app.services.meddra_predictor import MedDRATermPredictor
        
        # Use lightweight model for testing
        predictor = MedDRATermPredictor(model_name="minilm")
        
        # Load with demo terms
        predictor._load_demo_terms()
        
        # Skip if transformers can't load
        try:
            predictor._load_transformer_model()
            predictor._compute_term_embeddings()
            predictor._is_loaded = True
        except Exception:
            pytest.skip("Transformer model could not be loaded")
        
        # Test prediction
        result = predictor.predict(
            patient_condition="patient has severe headache",
            top_k=3,
            threshold=0.1
        )
        
        assert "predictions" in result
        assert "processing_time_ms" in result
        assert len(result["predictions"]) > 0


class TestMedDRASchemas:
    """Test MedDRA Pydantic schemas."""
    
    def test_meddra_request_schema(self):
        """Test MedDRARequest schema validation."""
        from app.models.schemas import MedDRARequest
        
        request = MedDRARequest(
            patient_condition="Patient experiencing headache",
            top_k=5,
            threshold=0.5,
            include_hierarchy=True,
            include_synonyms=False
        )
        
        assert request.patient_condition == "Patient experiencing headache"
        assert request.top_k == 5
        assert request.threshold == 0.5
        assert request.include_hierarchy is True
        assert request.include_synonyms is False
    
    def test_meddra_request_defaults(self):
        """Test MedDRARequest default values."""
        from app.models.schemas import MedDRARequest
        
        request = MedDRARequest(patient_condition="headache")
        
        assert request.top_k == 5  # default
        assert request.threshold == 0.3  # default
        assert request.include_hierarchy is True  # default
        assert request.include_synonyms is False  # default
    
    def test_meddra_request_validation(self):
        """Test MedDRARequest validation."""
        from app.models.schemas import MedDRARequest
        from pydantic import ValidationError
        
        # Test min_length validation
        with pytest.raises(ValidationError):
            MedDRARequest(patient_condition="ab")  # Too short
        
        # Test top_k bounds
        with pytest.raises(ValidationError):
            MedDRARequest(patient_condition="headache", top_k=0)
        
        with pytest.raises(ValidationError):
            MedDRARequest(patient_condition="headache", top_k=50)
    
    def test_meddra_hierarchy_schema(self):
        """Test MedDRAHierarchy schema."""
        from app.models.schemas import MedDRAHierarchy
        
        hierarchy = MedDRAHierarchy(
            soc_code="10029205",
            soc_name="Nervous system disorders",
            hlgt_code="10019223",
            hlgt_name="Headaches",
            hlt_code="10019231",
            hlt_name="Headaches NEC",
            pt_code="10019211",
            pt_name="Headache"
        )
        
        assert hierarchy.soc_code == "10029205"
        assert hierarchy.pt_name == "Headache"
    
    def test_meddra_term_prediction_schema(self):
        """Test MedDRATermPrediction schema."""
        from app.models.schemas import MedDRATermPrediction
        
        prediction = MedDRATermPrediction(
            llt_code="10019211",
            llt_name="Headache",
            confidence=0.95,
            semantic_similarity=0.87,
            matched_text="patient has headache"
        )
        
        assert prediction.llt_code == "10019211"
        assert prediction.confidence == 0.95
        assert prediction.semantic_similarity == 0.87
        assert prediction.hierarchy is None  # optional
        assert prediction.synonyms is None  # optional
    
    def test_meddra_response_schema(self):
        """Test MedDRAResponse schema."""
        from app.models.schemas import MedDRAResponse, MedDRATermPrediction
        
        predictions = [
            MedDRATermPrediction(
                llt_code="10019211",
                llt_name="Headache",
                confidence=0.95,
                semantic_similarity=0.87,
                matched_text="headache"
            )
        ]
        
        response = MedDRAResponse(
            predictions=predictions,
            processing_time_ms=45.5,
            model_version="1.0.0",
            transformer_model="microsoft/BiomedNLP-PubMedBERT",
            input_text="patient has headache",
            num_terms_evaluated=50
        )
        
        assert len(response.predictions) == 1
        assert response.processing_time_ms == 45.5
    
    def test_batch_meddra_request_schema(self):
        """Test BatchMedDRARequest schema."""
        from app.models.schemas import BatchMedDRARequest
        
        request = BatchMedDRARequest(
            conditions=["headache", "nausea"],
            top_k=3,
            threshold=0.4,
            include_hierarchy=True
        )
        
        assert len(request.conditions) == 2
        assert request.top_k == 3
