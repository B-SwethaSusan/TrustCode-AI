"""
Audit Risk API Router - Risk assessment endpoints.
"""
from fastapi import APIRouter, HTTPException, status
from loguru import logger

from app.models.schemas import (
    AuditRiskRequest,
    AuditRiskResponse,
    ErrorResponse,
    RiskLevel
)
from app.services.risk_analyzer import risk_analyzer_service

router = APIRouter(prefix="/audit", tags=["Audit & Risk"])


@router.post(
    "-risk",
    response_model=AuditRiskResponse,
    responses={
        200: {"description": "Risk assessment completed"},
        400: {"model": ErrorResponse, "description": "Invalid request"},
        500: {"model": ErrorResponse, "description": "Internal server error"}
    },
    summary="Assess audit risk and revenue impact",
    description="""
    Analyze claim data for audit risk and potential revenue impact.
    
    The assessment uses:
    - Isolation Forest for anomaly detection
    - XGBoost for revenue risk classification
    - Rule-based risk factors
    
    Returns a composite risk score, risk level, contributing factors,
    and recommendations for risk mitigation.
    """
)
async def assess_audit_risk(request: AuditRiskRequest) -> AuditRiskResponse:
    """
    Assess audit risk for a claim.
    
    - **icd_codes**: List of ICD-10 diagnosis codes
    - **cpt_codes**: Optional list of CPT procedure codes
    - **claim_amount**: Optional total claim amount in USD
    - **provider_specialty**: Optional provider specialty
    - **patient_age**: Optional patient age
    - **length_of_stay**: Optional length of stay in days
    """
    try:
        response = risk_analyzer_service.analyze_risk(request)
        return response
    
    except ValueError as e:
        logger.error(f"Risk assessment validation error: {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )
    
    except Exception as e:
        logger.exception(f"Risk assessment error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred during risk assessment"
        )


@router.post(
    "-risk/batch",
    response_model=list[AuditRiskResponse],
    summary="Batch audit risk assessment",
    description="Assess audit risk for multiple claims in a single request."
)
async def batch_assess_risk(requests: list[AuditRiskRequest]) -> list[AuditRiskResponse]:
    """
    Batch audit risk assessment.
    
    - **requests**: List of audit risk requests (max 50)
    """
    if len(requests) > 50:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Maximum 50 claims per batch request"
        )
    
    try:
        responses = []
        for req in requests:
            response = risk_analyzer_service.analyze_risk(req)
            responses.append(response)
        
        return responses
    
    except Exception as e:
        logger.exception(f"Batch risk assessment error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred during batch risk assessment"
        )


@router.get(
    "/risk-levels",
    response_model=dict,
    summary="Get risk level definitions",
    description="Returns the definitions and thresholds for risk levels."
)
async def get_risk_levels():
    """Get risk level definitions and thresholds."""
    return {
        "levels": [
            {
                "level": RiskLevel.LOW.value,
                "score_range": "0.00 - 0.24",
                "description": "Low audit risk. Standard documentation sufficient.",
                "color": "#22c55e"  # green
            },
            {
                "level": RiskLevel.MEDIUM.value,
                "score_range": "0.25 - 0.49",
                "description": "Moderate audit risk. Review documentation completeness.",
                "color": "#eab308"  # yellow
            },
            {
                "level": RiskLevel.HIGH.value,
                "score_range": "0.50 - 0.74",
                "description": "High audit risk. Consider pre-billing review.",
                "color": "#f97316"  # orange
            },
            {
                "level": RiskLevel.CRITICAL.value,
                "score_range": "0.75 - 1.00",
                "description": "Critical audit risk. Mandatory review recommended.",
                "color": "#ef4444"  # red
            }
        ],
        "model_info": {
            "anomaly_detection": "Isolation Forest",
            "risk_classification": "XGBoost",
            "features_used": [
                "Number of ICD codes",
                "Number of CPT codes",
                "Claim amount",
                "Provider specialty",
                "Patient age",
                "Length of stay",
                "High-risk code presence"
            ]
        }
    }


@router.get(
    "/high-risk-codes",
    response_model=dict,
    summary="Get high-risk ICD-10 codes",
    description="Returns the list of ICD-10 codes that are commonly audited."
)
async def get_high_risk_codes():
    """Get list of high-risk ICD-10 codes."""
    service = risk_analyzer_service
    
    return {
        "high_risk_codes": list(service.high_risk_codes),
        "description": "These codes are commonly flagged for audit due to high reimbursement or complexity",
        "chronic_condition_codes": list(service.chronic_codes),
        "note": "Claims with these codes may require additional documentation"
    }


@router.get(
    "/specialty-benchmarks",
    response_model=dict,
    summary="Get specialty claim benchmarks",
    description="Returns average claim amounts by specialty for comparison."
)
async def get_specialty_benchmarks():
    """Get specialty claim amount benchmarks."""
    service = risk_analyzer_service
    
    benchmarks = [
        {
            "specialty": specialty,
            "average_claim": amount,
            "description": f"Average claim amount for {specialty}"
        }
        for specialty, amount in service.specialty_averages.items()
        if specialty != "default"
    ]
    
    return {
        "benchmarks": benchmarks,
        "note": "Claims significantly above these averages may trigger review",
        "threshold_multiplier": 1.5
    }
