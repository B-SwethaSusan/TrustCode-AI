"""
Unit tests for backend services.
"""
import pytest
from unittest.mock import MagicMock, patch
import sys
import os

# Add path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestRuleValidatorService:
    """Unit tests for the rule validator service."""
    
    @pytest.fixture
    def validator(self):
        """Create validator service instance."""
        from app.services.rule_validator import RuleValidatorService
        return RuleValidatorService()
    
    def test_icd10_pattern_valid(self, validator):
        """Test valid ICD-10 code patterns."""
        valid_codes = ["I10", "E11.9", "J44.1", "A00.0", "Z99.89"]
        
        for code in valid_codes:
            assert validator.icd10_pattern.match(code), f"{code} should be valid"
    
    def test_icd10_pattern_invalid(self, validator):
        """Test invalid ICD-10 code patterns."""
        invalid_codes = ["123", "ABCD", "I1", "I10.", "I10.12345"]
        
        for code in invalid_codes:
            assert not validator.icd10_pattern.match(code), f"{code} should be invalid"
    
    def test_cpt_pattern_valid(self, validator):
        """Test valid CPT code patterns."""
        valid_codes = ["99213", "99215", "93000", "71046"]
        
        for code in valid_codes:
            assert validator.cpt_pattern.match(code), f"{code} should be valid"
    
    def test_cpt_pattern_invalid(self, validator):
        """Test invalid CPT code patterns."""
        invalid_codes = ["9921", "992133", "ABCDE", "99-13"]
        
        for code in invalid_codes:
            assert not validator.cpt_pattern.match(code), f"{code} should be invalid"
    
    def test_male_only_codes_loaded(self, validator):
        """Test that male-only codes are loaded."""
        assert len(validator.male_only_codes) > 0
        assert "N40" in validator.male_only_codes or "C61" in validator.male_only_codes
    
    def test_female_only_codes_loaded(self, validator):
        """Test that female-only codes are loaded."""
        assert len(validator.female_only_codes) > 0
    
    def test_mutually_exclusive_codes_loaded(self, validator):
        """Test that mutually exclusive rules are loaded."""
        assert len(validator.mutually_exclusive) > 0


class TestRiskAnalyzerService:
    """Unit tests for the risk analyzer service."""
    
    @pytest.fixture
    def analyzer(self):
        """Create risk analyzer service instance."""
        from app.services.risk_analyzer import RiskAnalyzerService
        return RiskAnalyzerService()
    
    def test_high_risk_codes_defined(self, analyzer):
        """Test that high-risk codes are defined."""
        assert len(analyzer.high_risk_codes) > 0
        assert "E11.65" in analyzer.high_risk_codes
    
    def test_chronic_codes_defined(self, analyzer):
        """Test that chronic condition codes are defined."""
        assert len(analyzer.chronic_codes) > 0
        assert "I10" in analyzer.chronic_codes
    
    def test_specialty_averages_defined(self, analyzer):
        """Test that specialty average claims are defined."""
        assert "cardiology" in analyzer.specialty_averages
        assert "emergency" in analyzer.specialty_averages
        assert "default" in analyzer.specialty_averages
    
    def test_get_specialty_average(self, analyzer):
        """Test getting specialty average claims."""
        cardio_avg = analyzer.specialty_averages.get("cardiology", 300)
        default_avg = analyzer.specialty_averages.get("default", 300)
        
        assert cardio_avg > 0
        assert default_avg > 0


class TestClaimFeatures:
    """Test ClaimFeatures dataclass."""
    
    def test_claim_features_creation(self):
        """Test creating ClaimFeatures instance."""
        from app.services.risk_analyzer import ClaimFeatures
        
        features = ClaimFeatures(
            num_icd_codes=3,
            num_cpt_codes=2,
            claim_amount=500.0,
            avg_claim_amount=300.0,
            specialty_encoded=1,
            patient_age=65,
            length_of_stay=2,
            high_value_codes=1,
            chronic_conditions=2
        )
        
        assert features.num_icd_codes == 3
        assert features.claim_amount == 500.0
        assert features.patient_age == 65


class TestICDPredictorService:
    """Unit tests for the ICD predictor service."""
    
    @pytest.fixture
    def predictor(self):
        """Create predictor service instance with mocked model."""
        with patch("app.services.icd_predictor.model_manager") as mock_mm:
            mock_mm.is_loaded = True
            mock_mm.predict.return_value = (
                [
                    {"code": "I10", "description": "Hypertension", "confidence": 0.9}
                ],
                None
            )
            from app.services.icd_predictor import ICDPredictorService
            return ICDPredictorService()
    
    def test_predictor_has_model_manager(self, predictor):
        """Test that predictor has model manager reference."""
        assert hasattr(predictor, "model_manager")
    
    def test_predictor_has_version(self, predictor):
        """Test that predictor tracks model version."""
        assert hasattr(predictor, "_model_version")


class TestSchemaValidation:
    """Test Pydantic schema validation."""
    
    def test_prediction_request_validation(self):
        """Test PredictionRequest validation."""
        from app.models.schemas import PredictionRequest
        
        # Valid request
        request = PredictionRequest(
            clinical_text="Patient presents with chest pain and shortness of breath.",
            top_k=5,
            threshold=0.5
        )
        assert request.top_k == 5
        assert request.threshold == 0.5
    
    def test_prediction_request_defaults(self):
        """Test PredictionRequest default values."""
        from app.models.schemas import PredictionRequest
        
        request = PredictionRequest(
            clinical_text="Patient presents with chest pain and shortness of breath."
        )
        assert request.top_k == 10  # Default
        assert request.threshold == 0.3  # Default
        assert request.include_attention == False  # Default
    
    def test_prediction_request_text_min_length(self):
        """Test PredictionRequest text minimum length."""
        from app.models.schemas import PredictionRequest
        from pydantic import ValidationError
        
        with pytest.raises(ValidationError):
            PredictionRequest(clinical_text="Short")
    
    def test_validation_request_validation(self):
        """Test ValidationRequest validation."""
        from app.models.schemas import ValidationRequest
        
        request = ValidationRequest(
            icd_codes=["I10", "E11.9"],
            patient_age=65,
            patient_gender="M"
        )
        # Codes should be uppercased
        assert all(code.isupper() for code in request.icd_codes)
    
    def test_validation_request_code_normalization(self):
        """Test that codes are normalized to uppercase."""
        from app.models.schemas import ValidationRequest
        
        request = ValidationRequest(
            icd_codes=["i10", "e11.9", "  j44.1  "]
        )
        assert "I10" in request.icd_codes
        assert "E11.9" in request.icd_codes
        assert "J44.1" in request.icd_codes
    
    def test_audit_request_validation(self):
        """Test AuditRiskRequest validation."""
        from app.models.schemas import AuditRiskRequest
        
        request = AuditRiskRequest(
            icd_codes=["I50.9"],
            claim_amount=1000.0,
            provider_specialty="cardiology"
        )
        assert request.claim_amount == 1000.0
    
    def test_risk_level_enum(self):
        """Test RiskLevel enum values."""
        from app.models.schemas import RiskLevel
        
        assert RiskLevel.LOW.value == "low"
        assert RiskLevel.MEDIUM.value == "medium"
        assert RiskLevel.HIGH.value == "high"
        assert RiskLevel.CRITICAL.value == "critical"
    
    def test_gender_enum(self):
        """Test Gender enum values."""
        from app.models.schemas import Gender
        
        assert Gender.MALE.value == "M"
        assert Gender.FEMALE.value == "F"
        assert Gender.OTHER.value == "O"
        assert Gender.UNKNOWN.value == "U"
    
    def test_code_prediction_schema(self):
        """Test CodePrediction schema."""
        from app.models.schemas import CodePrediction
        
        prediction = CodePrediction(
            code="I10",
            description="Essential hypertension",
            confidence=0.92,
            category="Circulatory"
        )
        assert prediction.confidence == 0.92
    
    def test_validation_issue_schema(self):
        """Test ValidationIssue schema."""
        from app.models.schemas import ValidationIssue, ValidationStatus
        
        issue = ValidationIssue(
            code="E10.9",
            issue_type="mutual_exclusion",
            message="Cannot use with E11.9",
            severity=ValidationStatus.ERROR,
            suggestion="Use only one diabetes type code"
        )
        assert issue.severity == ValidationStatus.ERROR
    
    def test_risk_factor_schema(self):
        """Test RiskFactor schema."""
        from app.models.schemas import RiskFactor
        
        factor = RiskFactor(
            factor="high_claim_amount",
            impact=0.85,
            description="Claim amount exceeds specialty average"
        )
        assert factor.impact == 0.85


class TestConfigSettings:
    """Test configuration settings."""
    
    def test_settings_loaded(self):
        """Test that settings can be loaded."""
        from app.config import settings
        
        assert settings.app_name
        assert settings.app_version
    
    def test_settings_defaults(self):
        """Test settings have reasonable defaults."""
        from app.config import settings
        
        assert settings.max_sequence_length > 0
        assert settings.num_labels > 0


@pytest.mark.skip(reason="rule_engine module is outside backend package - test from project root")
class TestICDRules:
    """Test ICD-10 validation rules.
    
    Note: These tests are skipped when running from backend/ directory.
    Run from project root with PYTHONPATH set to include rule_engine.
    """
    
    def test_icd10_rules_import(self):
        """Test that ICD-10 rules can be imported."""
        from rule_engine.icd10_rules import icd10_rules
        
        assert icd10_rules is not None
    
    def test_cpt_rules_import(self):
        """Test that CPT rules can be imported."""
        from rule_engine.cpt_rules import cpt_rules
        
        assert cpt_rules is not None
    
    def test_validation_engine_import(self):
        """Test that validation engine can be imported."""
        from rule_engine.validation_engine import ValidationEngine
        
        engine = ValidationEngine()
        assert engine is not None
