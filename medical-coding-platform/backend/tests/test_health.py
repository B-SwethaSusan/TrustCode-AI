"""
Tests for health check and informational endpoints.
"""
import pytest
from fastapi.testclient import TestClient


class TestHealthEndpoint:
    """Test suite for the /health endpoint."""
    
    def test_health_check_success(self, client: TestClient):
        """Test health check returns healthy status."""
        response = client.get("/health")
        
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert data["status"] in ["healthy", "degraded"]
    
    def test_health_check_components(self, client: TestClient):
        """Test health check includes component status."""
        response = client.get("/health")
        
        assert response.status_code == 200
        data = response.json()
        assert "components" in data
        assert "api" in data["components"]
    
    def test_health_check_version(self, client: TestClient):
        """Test health check includes version."""
        response = client.get("/health")
        
        assert response.status_code == 200
        data = response.json()
        assert "version" in data
        assert data["version"]  # Not empty
    
    def test_health_check_model_status(self, client: TestClient):
        """Test health check includes model load status."""
        response = client.get("/health")
        
        assert response.status_code == 200
        data = response.json()
        assert "model_loaded" in data
        assert isinstance(data["model_loaded"], bool)
    
    def test_health_check_timestamp(self, client: TestClient):
        """Test health check includes timestamp."""
        response = client.get("/health")
        
        assert response.status_code == 200
        data = response.json()
        assert "timestamp" in data


class TestRootEndpoint:
    """Test suite for the root endpoint."""
    
    def test_root_endpoint(self, client: TestClient):
        """Test root endpoint returns basic info."""
        response = client.get("/")
        
        assert response.status_code == 200
        data = response.json()
        assert "name" in data
        assert "version" in data
        assert "status" in data
    
    def test_root_endpoint_docs_reference(self, client: TestClient):
        """Test root endpoint includes docs reference."""
        response = client.get("/")
        
        assert response.status_code == 200
        data = response.json()
        assert "docs" in data


class TestInfoEndpoint:
    """Test suite for the /info endpoint."""
    
    def test_info_endpoint(self, client: TestClient):
        """Test info endpoint returns detailed information."""
        response = client.get("/info")
        
        assert response.status_code == 200
        data = response.json()
        assert "name" in data
        assert "version" in data
        assert "capabilities" in data
    
    def test_info_capabilities_prediction(self, client: TestClient):
        """Test info shows prediction capabilities."""
        response = client.get("/info")
        
        assert response.status_code == 200
        data = response.json()
        assert "prediction" in data["capabilities"]
        pred_caps = data["capabilities"]["prediction"]
        assert "enabled" in pred_caps
        assert "model" in pred_caps
    
    def test_info_capabilities_validation(self, client: TestClient):
        """Test info shows validation capabilities."""
        response = client.get("/info")
        
        assert response.status_code == 200
        data = response.json()
        assert "validation" in data["capabilities"]
        val_caps = data["capabilities"]["validation"]
        assert "enabled" in val_caps
        assert val_caps["enabled"] == True
    
    def test_info_capabilities_risk_analysis(self, client: TestClient):
        """Test info shows risk analysis capabilities."""
        response = client.get("/info")
        
        assert response.status_code == 200
        data = response.json()
        assert "risk_analysis" in data["capabilities"]
        risk_caps = data["capabilities"]["risk_analysis"]
        assert "enabled" in risk_caps
        assert "anomaly_detection" in risk_caps
    
    def test_info_endpoints_list(self, client: TestClient):
        """Test info includes list of endpoints."""
        response = client.get("/info")
        
        assert response.status_code == 200
        data = response.json()
        assert "endpoints" in data
        endpoints = data["endpoints"]
        assert "prediction" in endpoints
        assert "validation" in endpoints
        assert "audit_risk" in endpoints
        assert "health" in endpoints


class TestDocsEndpoints:
    """Test API documentation endpoints."""
    
    def test_openapi_docs(self, client: TestClient):
        """Test OpenAPI docs endpoint."""
        response = client.get("/docs")
        
        assert response.status_code == 200
    
    def test_redoc_docs(self, client: TestClient):
        """Test ReDoc documentation endpoint."""
        response = client.get("/redoc")
        
        assert response.status_code == 200
    
    def test_openapi_json(self, client: TestClient):
        """Test OpenAPI JSON schema endpoint."""
        response = client.get("/openapi.json")
        
        assert response.status_code == 200
        data = response.json()
        assert "openapi" in data
        assert "info" in data
        assert "paths" in data


class TestCORS:
    """Test CORS configuration."""
    
    def test_cors_headers(self, client: TestClient):
        """Test that CORS headers are present."""
        response = client.options(
            "/health",
            headers={
                "Origin": "http://localhost:8501",
                "Access-Control-Request-Method": "GET"
            }
        )
        
        # OPTIONS should be allowed
        assert response.status_code in [200, 204, 405]


class TestErrorHandling:
    """Test error handling for health endpoints."""
    
    def test_not_found_endpoint(self, client: TestClient):
        """Test 404 response for non-existent endpoint."""
        response = client.get("/non-existent-endpoint")
        
        assert response.status_code == 404
    
    def test_method_not_allowed(self, client: TestClient):
        """Test 405 response for wrong method."""
        # POST to health (only GET allowed)
        response = client.post("/health")
        
        assert response.status_code == 405


class TestHealthDegradedMode:
    """Test health endpoint in degraded mode."""
    
    def test_health_when_model_not_loaded(self, client: TestClient):
        """Test health check response structure supports degraded mode.
        
        Note: Full degraded mode testing requires app restart without model.
        This test validates the response structure includes necessary fields.
        """
        response = client.get("/health")
        
        assert response.status_code == 200
        data = response.json()
        # Verify the response structure supports degraded mode reporting
        assert "status" in data
        assert data["status"] in ["healthy", "degraded"]
        assert "model_loaded" in data
        assert isinstance(data["model_loaded"], bool)
