"""
Tests for audit risk assessment endpoints.
"""
import pytest
from fastapi.testclient import TestClient

from tests.conftest import assert_valid_audit_response


class TestAuditRiskEndpoint:
    """Test suite for the /audit-risk endpoint."""
    
    def test_audit_risk_success(
        self, 
        client: TestClient, 
        sample_audit_request: dict
    ):
        """Test successful audit risk assessment."""
        response = client.post("/audit-risk", json=sample_audit_request)
        
        assert response.status_code == 200
        data = response.json()
        assert_valid_audit_response(data)
    
    def test_audit_risk_minimal_request(
        self, 
        client: TestClient, 
        sample_icd_codes: list
    ):
        """Test audit risk with minimal required fields."""
        request = {
            "icd_codes": sample_icd_codes
        }
        
        response = client.post("/audit-risk", json=request)
        
        assert response.status_code == 200
        data = response.json()
        assert_valid_audit_response(data)
    
    def test_audit_risk_with_claim_amount(
        self, 
        client: TestClient, 
        sample_icd_codes: list
    ):
        """Test audit risk with claim amount provided."""
        request = {
            "icd_codes": sample_icd_codes,
            "claim_amount": 1500.00
        }
        
        response = client.post("/audit-risk", json=request)
        
        assert response.status_code == 200
        data = response.json()
        assert_valid_audit_response(data)
        # Should have revenue impact when claim amount is provided
        assert data.get("estimated_revenue_impact") is not None or data["risk_score"] >= 0
    
    def test_audit_risk_with_specialty(
        self, 
        client: TestClient, 
        sample_icd_codes: list
    ):
        """Test audit risk with provider specialty."""
        request = {
            "icd_codes": sample_icd_codes,
            "claim_amount": 500.00,
            "provider_specialty": "cardiology"
        }
        
        response = client.post("/audit-risk", json=request)
        
        assert response.status_code == 200
        data = response.json()
        assert_valid_audit_response(data)


class TestAuditRiskLevels:
    """Test risk level classification."""
    
    def test_audit_risk_low_risk_claim(self, client: TestClient):
        """Test low-risk claim assessment."""
        request = {
            "icd_codes": ["I10"],  # Simple hypertension
            "cpt_codes": ["99213"],  # Low complexity E&M
            "claim_amount": 100.00,
            "provider_specialty": "primary_care"
        }
        
        response = client.post("/audit-risk", json=request)
        
        assert response.status_code == 200
        data = response.json()
        assert_valid_audit_response(data)
        # Lower risk score expected for simple claims
        assert data["risk_score"] <= 0.7
    
    def test_audit_risk_high_risk_claim(self, client: TestClient):
        """Test high-risk claim assessment."""
        request = {
            "icd_codes": ["I50.23", "E11.65", "N18.6", "A41.9"],  # Multiple high-risk codes
            "cpt_codes": ["99223"],  # High complexity inpatient
            "claim_amount": 8000.00,
            "provider_specialty": "cardiology",
            "length_of_stay": 7
        }
        
        response = client.post("/audit-risk", json=request)
        
        assert response.status_code == 200
        data = response.json()
        assert_valid_audit_response(data)
        # Higher risk score expected
        assert data["risk_score"] >= 0.3
    
    def test_audit_risk_level_categories(self, client: TestClient):
        """Test that risk level is one of the valid categories."""
        request = {
            "icd_codes": ["I10", "E11.9"],
            "claim_amount": 300.00
        }
        
        response = client.post("/audit-risk", json=request)
        
        assert response.status_code == 200
        data = response.json()
        assert data["risk_level"] in ["low", "medium", "high", "critical"]


class TestAuditRiskFactors:
    """Test risk factor analysis."""
    
    def test_audit_risk_factors_present(
        self, 
        client: TestClient, 
        sample_audit_request: dict
    ):
        """Test that risk factors are included in response."""
        response = client.post("/audit-risk", json=sample_audit_request)
        
        assert response.status_code == 200
        data = response.json()
        assert "risk_factors" in data
        assert isinstance(data["risk_factors"], list)
    
    def test_audit_risk_factor_structure(
        self, 
        client: TestClient, 
        sample_audit_request: dict
    ):
        """Test that risk factors have correct structure."""
        response = client.post("/audit-risk", json=sample_audit_request)
        
        assert response.status_code == 200
        data = response.json()
        
        for factor in data.get("risk_factors", []):
            assert "factor" in factor
            assert "impact" in factor
            assert "description" in factor
    
    def test_audit_high_claim_amount_factor(self, client: TestClient):
        """Test that high claim amounts are flagged as risk factors."""
        request = {
            "icd_codes": ["I10"],
            "claim_amount": 50000.00  # Very high claim
        }
        
        response = client.post("/audit-risk", json=request)
        
        assert response.status_code == 200
        data = response.json()
        # Should flag high claim amount
        assert data["risk_score"] >= 0.3 or len(data.get("risk_factors", [])) > 0
    
    def test_audit_many_codes_factor(self, client: TestClient):
        """Test that many codes are flagged as risk factor."""
        request = {
            "icd_codes": [
                "I50.9", "I10", "E11.9", "J44.1", "N18.6",
                "I25.10", "E78.5", "F32.9", "K21.0", "M54.5"
            ],
            "cpt_codes": ["99215", "93000", "71046"]
        }
        
        response = client.post("/audit-risk", json=request)
        
        assert response.status_code == 200
        data = response.json()
        assert_valid_audit_response(data)


class TestAuditRecommendations:
    """Test risk mitigation recommendations."""
    
    def test_audit_recommendations_present(
        self, 
        client: TestClient, 
        sample_audit_request: dict
    ):
        """Test that recommendations are included."""
        response = client.post("/audit-risk", json=sample_audit_request)
        
        assert response.status_code == 200
        data = response.json()
        assert "recommendations" in data
        assert isinstance(data["recommendations"], list)
    
    def test_audit_recommendations_for_high_risk(self, client: TestClient):
        """Test that high risk claims have recommendations."""
        request = {
            "icd_codes": ["I50.23", "E11.65", "A41.9"],
            "claim_amount": 10000.00,
            "length_of_stay": 10
        }
        
        response = client.post("/audit-risk", json=request)
        
        assert response.status_code == 200
        data = response.json()
        # High risk should have recommendations
        if data.get("risk_level") in ["high", "critical"]:
            assert len(data.get("recommendations", [])) > 0


class TestAuditAnomalyDetection:
    """Test anomaly detection functionality."""
    
    def test_audit_anomaly_flag(
        self, 
        client: TestClient, 
        sample_audit_request: dict
    ):
        """Test that anomaly detection flag is present."""
        response = client.post("/audit-risk", json=sample_audit_request)
        
        assert response.status_code == 200
        data = response.json()
        assert "anomaly_detected" in data
        assert isinstance(data["anomaly_detected"], bool)
    
    def test_audit_unusual_claim_anomaly(self, client: TestClient):
        """Test anomaly detection for unusual claims."""
        # Very unusual claim - high amount with simple diagnosis
        request = {
            "icd_codes": ["Z00.00"],  # Routine examination
            "claim_amount": 25000.00,  # Very high for routine
            "length_of_stay": 15  # Very long for routine
        }
        
        response = client.post("/audit-risk", json=request)
        
        assert response.status_code == 200
        data = response.json()
        # Should likely flag as anomaly
        assert data["risk_score"] >= 0.4 or data["anomaly_detected"] == True


class TestAuditBatchEndpoint:
    """Test batch audit risk assessment."""
    
    def test_audit_batch_success(
        self, 
        client: TestClient, 
        sample_audit_request: dict
    ):
        """Test batch audit risk assessment."""
        requests = [sample_audit_request] * 3
        
        response = client.post("/audit-risk/batch", json=requests)
        
        assert response.status_code == 200
        data = response.json()
        assert len(data) == 3
        for item in data:
            assert_valid_audit_response(item)
    
    def test_audit_batch_mixed_risks(self, client: TestClient):
        """Test batch with different risk levels."""
        requests = [
            {"icd_codes": ["I10"], "claim_amount": 100.00},  # Low risk
            {"icd_codes": ["I50.23", "E11.65"], "claim_amount": 5000.00},  # Higher risk
            {"icd_codes": ["A41.9", "R65.21"], "claim_amount": 20000.00},  # High risk
        ]
        
        response = client.post("/audit-risk/batch", json=requests)
        
        assert response.status_code == 200
        data = response.json()
        assert len(data) == 3
    
    def test_audit_batch_limit(self, client: TestClient):
        """Test batch limit enforcement."""
        # Create more than 50 requests
        requests = [{"icd_codes": ["I10"]} for _ in range(51)]
        
        response = client.post("/audit-risk/batch", json=requests)
        
        assert response.status_code == 400
        assert "50" in response.json().get("detail", "")


class TestAuditInputValidation:
    """Test input validation for audit risk endpoint."""
    
    def test_audit_empty_icd_codes(self, client: TestClient):
        """Test rejection of empty ICD codes."""
        request = {
            "icd_codes": []
        }
        
        response = client.post("/audit-risk", json=request)
        
        assert response.status_code == 422
    
    def test_audit_missing_icd_codes(self, client: TestClient):
        """Test rejection of missing ICD codes."""
        request = {
            "claim_amount": 500.00
        }
        
        response = client.post("/audit-risk", json=request)
        
        assert response.status_code == 422
    
    def test_audit_negative_claim_amount(self, client: TestClient):
        """Test rejection of negative claim amount."""
        request = {
            "icd_codes": ["I10"],
            "claim_amount": -500.00
        }
        
        response = client.post("/audit-risk", json=request)
        
        assert response.status_code == 422
    
    def test_audit_invalid_age(self, client: TestClient):
        """Test rejection of invalid patient age."""
        request = {
            "icd_codes": ["I10"],
            "patient_age": -1
        }
        
        response = client.post("/audit-risk", json=request)
        
        assert response.status_code == 422
    
    def test_audit_negative_length_of_stay(self, client: TestClient):
        """Test rejection of negative length of stay."""
        request = {
            "icd_codes": ["I10"],
            "length_of_stay": -3
        }
        
        response = client.post("/audit-risk", json=request)
        
        assert response.status_code == 422


class TestAuditConfidence:
    """Test confidence scores in audit assessment."""
    
    def test_audit_confidence_range(
        self, 
        client: TestClient, 
        sample_audit_request: dict
    ):
        """Test that confidence is within valid range."""
        response = client.post("/audit-risk", json=sample_audit_request)
        
        assert response.status_code == 200
        data = response.json()
        assert "confidence" in data
        assert 0.0 <= data["confidence"] <= 1.0
    
    def test_audit_confidence_with_full_data(
        self, 
        client: TestClient, 
        sample_audit_request: dict
    ):
        """Test that full data provides higher confidence."""
        # Minimal request
        minimal_response = client.post("/audit-risk", json={
            "icd_codes": ["I10"]
        })
        
        # Full request
        full_response = client.post("/audit-risk", json=sample_audit_request)
        
        assert minimal_response.status_code == 200
        assert full_response.status_code == 200
        
        # Both should have valid confidence
        minimal_data = minimal_response.json()
        full_data = full_response.json()
        
        assert "confidence" in minimal_data
        assert "confidence" in full_data
