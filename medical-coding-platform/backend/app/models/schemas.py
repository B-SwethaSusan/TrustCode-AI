"""
Pydantic models for API request/response schemas.
"""
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field, field_validator
from enum import Enum
from datetime import datetime


# ============================================================================
# Enums
# ============================================================================

class Gender(str, Enum):
    """Patient gender enumeration."""
    MALE = "M"
    FEMALE = "F"
    OTHER = "O"
    UNKNOWN = "U"


class RiskLevel(str, Enum):
    """Risk level enumeration."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ValidationStatus(str, Enum):
    """Validation status enumeration."""
    VALID = "valid"
    WARNING = "warning"
    ERROR = "error"


# ============================================================================
# Code Prediction Schemas
# ============================================================================

class PredictionRequest(BaseModel):
    """Request schema for ICD-10 code prediction."""
    clinical_text: str = Field(
        ...,
        min_length=10,
        max_length=50000,
        description="Clinical note text for code prediction"
    )
    top_k: int = Field(
        default=10,
        ge=1,
        le=50,
        description="Number of top predictions to return"
    )
    threshold: float = Field(
        default=0.3,
        ge=0.0,
        le=1.0,
        description="Minimum confidence threshold for predictions"
    )
    include_attention: bool = Field(
        default=False,
        description="Include attention weights for text highlighting"
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "clinical_text": "Patient presents with chest pain and shortness of breath. History of hypertension and diabetes.",
                "top_k": 5,
                "threshold": 0.3,
                "include_attention": True
            }
        }


class CodePrediction(BaseModel):
    """Individual code prediction."""
    code: str = Field(..., description="ICD-10 code")
    description: str = Field(default="", description="Code description")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Prediction confidence")
    category: Optional[str] = Field(default=None, description="Code category")


class TextHighlight(BaseModel):
    """Text span with attention weight."""
    text: str = Field(..., description="Text span")
    start: int = Field(..., description="Start character index")
    end: int = Field(..., description="End character index")
    weight: float = Field(..., description="Attention weight")


class PredictionResponse(BaseModel):
    """Response schema for code prediction."""
    
    model_config = {"protected_namespaces": ()}
    
    predictions: List[CodePrediction] = Field(..., description="Predicted codes")
    processing_time_ms: float = Field(..., description="Processing time in milliseconds")
    model_version: str = Field(..., description="Model version used")
    text_highlights: Optional[List[TextHighlight]] = Field(
        default=None,
        description="Text spans influencing predictions"
    )
    input_length: int = Field(..., description="Input text length in tokens")


# ============================================================================
# Code Validation Schemas
# ============================================================================

class ValidationRequest(BaseModel):
    """Request schema for code validation."""
    icd_codes: List[str] = Field(
        ...,
        min_length=1,
        max_length=50,
        description="List of ICD-10 codes to validate"
    )
    cpt_codes: Optional[List[str]] = Field(
        default=None,
        description="List of CPT codes to validate"
    )
    patient_age: Optional[int] = Field(
        default=None,
        ge=0,
        le=150,
        description="Patient age in years"
    )
    patient_gender: Optional[Gender] = Field(
        default=None,
        description="Patient gender"
    )
    
    @field_validator('icd_codes', 'cpt_codes')
    @classmethod
    def validate_codes(cls, v):
        if v:
            return [code.strip().upper() for code in v]
        return v
    
    class Config:
        json_schema_extra = {
            "example": {
                "icd_codes": ["I10", "E11.9", "J44.1"],
                "cpt_codes": ["99213", "93000"],
                "patient_age": 65,
                "patient_gender": "M"
            }
        }


class ValidationIssue(BaseModel):
    """Individual validation issue."""
    code: str = Field(..., description="Related code")
    issue_type: str = Field(..., description="Type of issue")
    message: str = Field(..., description="Issue description")
    severity: ValidationStatus = Field(..., description="Issue severity")
    suggestion: Optional[str] = Field(default=None, description="Suggested fix")


class ValidationResponse(BaseModel):
    """Response schema for code validation."""
    is_valid: bool = Field(..., description="Overall validation status")
    issues: List[ValidationIssue] = Field(default=[], description="Validation issues found")
    valid_codes: List[str] = Field(default=[], description="Codes that passed validation")
    invalid_codes: List[str] = Field(default=[], description="Codes that failed validation")
    warnings: List[str] = Field(default=[], description="Warning messages")


# ============================================================================
# Audit Risk Schemas
# ============================================================================

class AuditRiskRequest(BaseModel):
    """Request schema for audit risk assessment."""
    icd_codes: List[str] = Field(
        ...,
        min_length=1,
        description="List of ICD-10 codes"
    )
    cpt_codes: Optional[List[str]] = Field(
        default=None,
        description="List of CPT codes"
    )
    claim_amount: Optional[float] = Field(
        default=None,
        ge=0,
        description="Total claim amount in USD"
    )
    provider_specialty: Optional[str] = Field(
        default=None,
        description="Provider specialty"
    )
    patient_age: Optional[int] = Field(
        default=None,
        ge=0,
        le=150,
        description="Patient age"
    )
    length_of_stay: Optional[int] = Field(
        default=None,
        ge=0,
        description="Length of stay in days (for inpatient)"
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "icd_codes": ["I50.9", "I10", "E11.9"],
                "cpt_codes": ["99223"],
                "claim_amount": 5000.00,
                "provider_specialty": "cardiology",
                "patient_age": 72,
                "length_of_stay": 3
            }
        }


class RiskFactor(BaseModel):
    """Individual risk factor."""
    factor: str = Field(..., description="Risk factor name")
    impact: float = Field(..., description="Impact score")
    description: str = Field(..., description="Factor description")


class AuditRiskResponse(BaseModel):
    """Response schema for audit risk assessment."""
    risk_score: float = Field(..., ge=0.0, le=1.0, description="Overall risk score")
    risk_level: RiskLevel = Field(..., description="Risk level category")
    anomaly_detected: bool = Field(..., description="Anomaly detection flag")
    risk_factors: List[RiskFactor] = Field(default=[], description="Contributing risk factors")
    estimated_revenue_impact: Optional[float] = Field(
        default=None,
        description="Estimated revenue impact in USD"
    )
    recommendations: List[str] = Field(default=[], description="Risk mitigation recommendations")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Assessment confidence")


# ============================================================================
# Health Check Schema
# ============================================================================

class HealthCheckResponse(BaseModel):
    """Health check response."""
    
    model_config = {"protected_namespaces": ()}
    
    status: str = Field(..., description="Service status")
    version: str = Field(..., description="API version")
    model_loaded: bool = Field(..., description="Model load status")
    timestamp: datetime = Field(..., description="Response timestamp")
    components: Dict[str, str] = Field(default={}, description="Component statuses")


# ============================================================================
# Error Schemas
# ============================================================================

class ErrorResponse(BaseModel):
    """Error response schema."""
    error: str = Field(..., description="Error type")
    message: str = Field(..., description="Error message")
    detail: Optional[Any] = Field(default=None, description="Error details")
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class BatchPredictionRequest(BaseModel):
    """Batch prediction request."""
    texts: List[str] = Field(
        ...,
        min_length=1,
        max_length=100,
        description="List of clinical texts"
    )
    top_k: int = Field(default=10, ge=1, le=50)
    threshold: float = Field(default=0.3, ge=0.0, le=1.0)


class BatchPredictionResponse(BaseModel):
    """Batch prediction response."""
    results: List[PredictionResponse] = Field(..., description="Prediction results")
    total_processing_time_ms: float = Field(..., description="Total processing time")
    batch_size: int = Field(..., description="Number of texts processed")


# ============================================================================
# MedDRA Term Prediction Schemas
# ============================================================================

class MedDRARequest(BaseModel):
    """Request schema for MedDRA term prediction from patient conditions."""
    patient_condition: str = Field(
        ...,
        min_length=3,
        max_length=10000,
        description="Patient condition description or clinical text"
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of top MedDRA terms to return"
    )
    threshold: float = Field(
        default=0.3,
        ge=0.0,
        le=1.0,
        description="Minimum confidence threshold for predictions"
    )
    include_hierarchy: bool = Field(
        default=True,
        description="Include full MedDRA hierarchy in response"
    )
    include_synonyms: bool = Field(
        default=False,
        description="Include synonyms for matched terms"
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "patient_condition": "Patient experiencing severe headache with nausea and dizziness",
                "top_k": 5,
                "threshold": 0.3,
                "include_hierarchy": True,
                "include_synonyms": True
            }
        }


class MedDRAHierarchy(BaseModel):
    """MedDRA hierarchical structure."""
    soc_code: str = Field(..., description="System Organ Class code")
    soc_name: str = Field(..., description="System Organ Class name")
    hlgt_code: str = Field(..., description="High Level Group Term code")
    hlgt_name: str = Field(..., description="High Level Group Term name")
    hlt_code: str = Field(..., description="High Level Term code")
    hlt_name: str = Field(..., description="High Level Term name")
    pt_code: str = Field(..., description="Preferred Term code")
    pt_name: str = Field(..., description="Preferred Term name")


class MedDRATermPrediction(BaseModel):
    """Individual MedDRA term prediction with accuracy scores."""
    llt_code: str = Field(..., description="Lowest Level Term code")
    llt_name: str = Field(..., description="Lowest Level Term name")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Prediction confidence/accuracy")
    semantic_similarity: float = Field(..., ge=0.0, le=1.0, description="Semantic similarity score")
    matched_text: str = Field(..., description="Text span that matched this term")
    hierarchy: Optional[MedDRAHierarchy] = Field(
        default=None,
        description="Full MedDRA hierarchy for this term"
    )
    synonyms: Optional[List[str]] = Field(
        default=None,
        description="Synonyms for this term"
    )


class MedDRAResponse(BaseModel):
    """Response schema for MedDRA term prediction."""
    
    model_config = {"protected_namespaces": ()}
    
    predictions: List[MedDRATermPrediction] = Field(..., description="Predicted MedDRA terms")
    processing_time_ms: float = Field(..., description="Processing time in milliseconds")
    model_version: str = Field(..., description="Model version used")
    transformer_model: str = Field(..., description="Transformer model used for embeddings")
    input_text: str = Field(..., description="Original input text")
    num_terms_evaluated: int = Field(..., description="Number of MedDRA terms evaluated")


class BatchMedDRARequest(BaseModel):
    """Batch MedDRA prediction request."""
    conditions: List[str] = Field(
        ...,
        min_length=1,
        max_length=50,
        description="List of patient conditions"
    )
    top_k: int = Field(default=5, ge=1, le=20)
    threshold: float = Field(default=0.3, ge=0.0, le=1.0)
    include_hierarchy: bool = Field(default=True)
    
    class Config:
        json_schema_extra = {
            "example": {
                "conditions": [
                    "Patient has fever and cough",
                    "Severe joint pain with swelling"
                ],
                "top_k": 3,
                "threshold": 0.4
            }
        }


class BatchMedDRAResponse(BaseModel):
    """Batch MedDRA prediction response."""
    results: List[MedDRAResponse] = Field(..., description="Prediction results")
    total_processing_time_ms: float = Field(..., description="Total processing time")
    batch_size: int = Field(..., description="Number of conditions processed")


# ============================================================================
# Validation Metrics Schemas
# ============================================================================

class ValidationTestCase(BaseModel):
    """Test case for validation."""
    input_text: str = Field(..., description="Input clinical text or condition")
    expected_codes: List[str] = Field(..., description="Expected code(s)")
    description: Optional[str] = Field(None, description="Test case description")


class ValidationMetricsRequest(BaseModel):
    """Request for validation metrics calculation."""
    test_cases: List[ValidationTestCase] = Field(..., min_length=1, description="Test cases to evaluate")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of predictions to consider")
    threshold: float = Field(default=0.3, ge=0.0, le=1.0, description="Confidence threshold")
    
    model_config = {
        "json_schema_extra": {
            "example": {
                "test_cases": [
                    {"input_text": "Patient has severe headache with nausea", "expected_codes": ["10019211", "10028813"]},
                    {"input_text": "Chest pain and shortness of breath", "expected_codes": ["10008479", "10013968"]}
                ],
                "top_k": 5,
                "threshold": 0.3
            }
        }
    }


class PredictionResult(BaseModel):
    """Individual prediction result for validation."""
    input_text: str = Field(..., description="Input text")
    expected_codes: List[str] = Field(..., description="Expected codes")
    predicted_codes: List[str] = Field(..., description="Predicted codes")
    predicted_confidences: List[float] = Field(..., description="Confidence scores")
    hit_at_1: bool = Field(..., description="Expected code found at position 1")
    hit_at_5: bool = Field(..., description="Expected code found in top 5")
    precision: float = Field(..., description="Precision for this case")
    recall: float = Field(..., description="Recall for this case")


class ValidationMetricsResponse(BaseModel):
    """Response with validation metrics."""
    # Overall metrics
    accuracy_at_1: float = Field(..., description="Accuracy at top-1 prediction")
    accuracy_at_5: float = Field(..., description="Accuracy at top-5 predictions")
    mean_precision: float = Field(..., description="Mean precision across all test cases")
    mean_recall: float = Field(..., description="Mean recall across all test cases")
    f1_score: float = Field(..., description="F1 score (harmonic mean of precision and recall)")
    
    # Per-case results
    results: List[PredictionResult] = Field(..., description="Per-case results")
    
    # Summary
    total_cases: int = Field(..., description="Total number of test cases")
    successful_predictions: int = Field(..., description="Cases with at least one correct prediction")
    mean_confidence: float = Field(..., description="Mean confidence of top predictions")
    processing_time_ms: float = Field(..., description="Total processing time")

