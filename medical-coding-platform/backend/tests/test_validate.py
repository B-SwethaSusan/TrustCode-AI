"""
Tests for code validation endpoints.
"""
import pytest
from fastapi.testclient import TestClient

from tests.conftest import assert_valid_validation_response


class TestValidateCodesEndpoint:
    """Test suite for the /validate-codes endpoint."""
    
    def test_validate_codes_success(
        self, 
        client: TestClient, 
        sample_validation_request: dict
    ):
        """Test successful validation with valid codes."""
        response = client.post("/validate-codes", json=sample_validation_request)
        
        assert response.status_code == 200
        data = response.json()
        assert_valid_validation_response(data)
    
    def test_validate_codes_icd_only(
        self, 
        client: TestClient, 
        sample_icd_codes: list
    ):
        """Test validation with only ICD codes."""
        request = {
            "icd_codes": sample_icd_codes
        }
        
        response = client.post("/validate-codes", json=request)
        
        assert response.status_code == 200
        data = response.json()
        assert_valid_validation_response(data)
    
    def test_validate_codes_with_patient_info(
        self, 
        client: TestClient, 
        sample_icd_codes: list
    ):
        """Test validation with patient demographics."""
        request = {
            "icd_codes": sample_icd_codes,
            "patient_age": 45,
            "patient_gender": "M"
        }
        
        response = client.post("/validate-codes", json=request)
        
        assert response.status_code == 200
        data = response.json()
        assert_valid_validation_response(data)
    
    def test_validate_single_code(self, client: TestClient):
        """Test validation with a single ICD code."""
        request = {
            "icd_codes": ["I10"]
        }
        
        response = client.post("/validate-codes", json=request)
        
        assert response.status_code == 200
        data = response.json()
        assert_valid_validation_response(data)


class TestValidateCodesFormatValidation:
    """Test ICD-10 and CPT code format validation."""
    
    def test_validate_valid_icd_formats(self, client: TestClient):
        """Test validation of correctly formatted ICD-10 codes."""
        request = {
            "icd_codes": [
                "I10",           # 3 characters
                "E11.9",         # With decimal, 1 digit
                "J44.11",        # With decimal, 2 digits
                "K80.00",        # With trailing zero
                "S72.001A",      # Long code with extension
            ]
        }
        
        response = client.post("/validate-codes", json=request)
        
        assert response.status_code == 200
        data = response.json()
        # At least some codes should pass format validation
        assert len(data.get("valid_codes", [])) > 0
    
    def test_validate_invalid_icd_formats(
        self, 
        client: TestClient, 
        invalid_icd_codes: list
    ):
        """Test rejection of invalid ICD-10 code formats."""
        request = {
            "icd_codes": invalid_icd_codes
        }
        
        response = client.post("/validate-codes", json=request)
        
        assert response.status_code == 200
        data = response.json()
        # Should have issues or invalid codes
        assert len(data.get("invalid_codes", [])) > 0 or len(data.get("issues", [])) > 0
    
    def test_validate_icd_format_endpoint(self, client: TestClient):
        """Test the dedicated ICD format validation endpoint."""
        codes = ["I10", "E11.9", "INVALID", "123"]
        
        response = client.post("/validate/icd-format", json=codes)
        
        assert response.status_code == 200
        data = response.json()
        assert "results" in data
        assert data["valid_count"] == 2  # I10 and E11.9
        assert data["invalid_count"] == 2  # INVALID and 123


class TestValidateGenderSpecificCodes:
    """Test gender-specific code validation."""
    
    def test_validate_male_code_for_male_patient(
        self, 
        client: TestClient, 
        gender_specific_codes_male: list
    ):
        """Test male-specific codes with male patient."""
        request = {
            "icd_codes": gender_specific_codes_male,
            "patient_gender": "M"
        }
        
        response = client.post("/validate-codes", json=request)
        
        assert response.status_code == 200
        data = response.json()
        # Should not have gender-related issues
        gender_issues = [
            i for i in data.get("issues", []) 
            if "gender" in i.get("message", "").lower()
        ]
        assert len(gender_issues) == 0
    
    def test_validate_male_code_for_female_patient(
        self, 
        client: TestClient, 
        gender_specific_codes_male: list
    ):
        """Test male-specific codes with female patient (should fail)."""
        request = {
            "icd_codes": gender_specific_codes_male,
            "patient_gender": "F"
        }
        
        response = client.post("/validate-codes", json=request)
        
        assert response.status_code == 200
        data = response.json()
        # Should have gender-related issues
        assert len(data.get("issues", [])) > 0 or data.get("is_valid") == False
    
    def test_validate_female_code_for_female_patient(
        self, 
        client: TestClient, 
        gender_specific_codes_female: list
    ):
        """Test female-specific codes with female patient."""
        request = {
            "icd_codes": gender_specific_codes_female,
            "patient_gender": "F"
        }
        
        response = client.post("/validate-codes", json=request)
        
        assert response.status_code == 200
        data = response.json()
        assert_valid_validation_response(data)
    
    def test_validate_female_code_for_male_patient(
        self, 
        client: TestClient, 
        gender_specific_codes_female: list
    ):
        """Test female-specific codes with male patient (should fail)."""
        request = {
            "icd_codes": gender_specific_codes_female,
            "patient_gender": "M"
        }
        
        response = client.post("/validate-codes", json=request)
        
        assert response.status_code == 200
        data = response.json()
        # Should have gender-related issues
        assert len(data.get("issues", [])) > 0 or data.get("is_valid") == False


class TestValidateMutuallyExclusiveCodes:
    """Test mutually exclusive code detection."""
    
    def test_validate_mutually_exclusive_diabetes(
        self, 
        client: TestClient, 
        mutually_exclusive_codes: list
    ):
        """Test that Type 1 and Type 2 diabetes codes are flagged."""
        request = {
            "icd_codes": mutually_exclusive_codes  # E10.9 and E11.9
        }
        
        response = client.post("/validate-codes", json=request)
        
        assert response.status_code == 200
        data = response.json()
        # Should have mutual exclusion issue
        assert len(data.get("issues", [])) > 0 or len(data.get("warnings", [])) > 0
    
    def test_validate_hypertension_conflict(self, client: TestClient):
        """Test conflicting hypertension codes."""
        request = {
            "icd_codes": ["I10", "I11.9"]  # Essential HTN vs HTN with heart disease
        }
        
        response = client.post("/validate-codes", json=request)
        
        assert response.status_code == 200
        data = response.json()
        # May have issues about code specificity
        assert_valid_validation_response(data)


class TestValidateAgeSpecificCodes:
    """Test age-specific code validation."""
    
    def test_validate_pediatric_code_for_child(self, client: TestClient):
        """Test pediatric codes with appropriate age."""
        request = {
            "icd_codes": ["P07.30"],  # Preterm newborn code
            "patient_age": 0
        }
        
        response = client.post("/validate-codes", json=request)
        
        assert response.status_code == 200
        assert_valid_validation_response(response.json())
    
    def test_validate_pediatric_code_for_adult(self, client: TestClient):
        """Test pediatric codes with adult age (should warn)."""
        request = {
            "icd_codes": ["P07.30"],  # Preterm newborn code
            "patient_age": 45
        }
        
        response = client.post("/validate-codes", json=request)
        
        assert response.status_code == 200
        data = response.json()
        # Should have age-related issues or warnings
        assert len(data.get("issues", [])) > 0 or len(data.get("warnings", [])) > 0
    
    def test_validate_adult_code_for_child(self, client: TestClient):
        """Test adult-only codes with pediatric age (should warn)."""
        request = {
            "icd_codes": ["K70.30"],  # Alcoholic liver disease
            "patient_age": 8
        }
        
        response = client.post("/validate-codes", json=request)
        
        assert response.status_code == 200
        data = response.json()
        # Should have age-related issues
        assert len(data.get("issues", [])) > 0 or len(data.get("warnings", [])) > 0


class TestValidateCodesInputValidation:
    """Test input validation for code validation endpoint."""
    
    def test_validate_empty_icd_codes(self, client: TestClient):
        """Test rejection of empty ICD codes list."""
        request = {
            "icd_codes": []
        }
        
        response = client.post("/validate-codes", json=request)
        
        assert response.status_code == 422
    
    def test_validate_missing_icd_codes(self, client: TestClient):
        """Test rejection of missing icd_codes field."""
        request = {
            "patient_age": 45
        }
        
        response = client.post("/validate-codes", json=request)
        
        assert response.status_code == 422
    
    def test_validate_invalid_age(self, client: TestClient):
        """Test rejection of invalid patient age."""
        request = {
            "icd_codes": ["I10"],
            "patient_age": -5
        }
        
        response = client.post("/validate-codes", json=request)
        
        assert response.status_code == 422
        
        request["patient_age"] = 200
        response = client.post("/validate-codes", json=request)
        
        assert response.status_code == 422
    
    def test_validate_invalid_gender(self, client: TestClient):
        """Test rejection of invalid gender value."""
        request = {
            "icd_codes": ["I10"],
            "patient_gender": "X"  # Invalid gender
        }
        
        response = client.post("/validate-codes", json=request)
        
        assert response.status_code == 422
    
    def test_validate_too_many_codes(self, client: TestClient):
        """Test rejection of too many ICD codes."""
        # Generate more than 50 codes
        codes = [f"I{str(i).zfill(2)}" for i in range(60)]
        request = {
            "icd_codes": codes
        }
        
        response = client.post("/validate-codes", json=request)
        
        assert response.status_code == 422


class TestValidateCPTICDCompatibility:
    """Test CPT-ICD code compatibility checks."""
    
    def test_validate_compatible_cpt_icd(self, client: TestClient):
        """Test compatible CPT and ICD code combinations."""
        request = {
            "icd_codes": ["I10", "I25.10"],  # Cardiac diagnoses
            "cpt_codes": ["93000"]  # ECG - compatible with cardiac
        }
        
        response = client.post("/validate-codes", json=request)
        
        assert response.status_code == 200
        assert_valid_validation_response(response.json())
    
    def test_validate_incompatible_cpt_icd(self, client: TestClient):
        """Test incompatible CPT and ICD code combinations."""
        request = {
            "icd_codes": ["J18.9"],  # Pneumonia
            "cpt_codes": ["59400"]  # Obstetric delivery - incompatible
        }
        
        response = client.post("/validate-codes", json=request)
        
        assert response.status_code == 200
        data = response.json()
        # May report warning about unusual combination
        assert_valid_validation_response(data)
