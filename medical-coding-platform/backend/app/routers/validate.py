"""
Validation API Router - Code validation endpoints.
"""
from fastapi import APIRouter, HTTPException, status
from loguru import logger

from app.models.schemas import (
    ValidationRequest,
    ValidationResponse,
    ErrorResponse
)
from app.services.rule_validator import rule_validator_service

router = APIRouter(prefix="/validate", tags=["Validation"])


@router.post(
    "-codes",
    response_model=ValidationResponse,
    responses={
        200: {"description": "Validation completed"},
        400: {"model": ErrorResponse, "description": "Invalid request"},
        500: {"model": ErrorResponse, "description": "Internal server error"}
    },
    summary="Validate ICD-10 and CPT code combinations",
    description="""
    Validate medical codes for consistency and compliance.
    
    Checks include:
    - ICD-10 code format validation
    - CPT code format validation
    - Gender-specific code consistency
    - Age-appropriate code validation
    - Mutually exclusive code detection
    - Required code combination checks
    - CPT-ICD compatibility validation
    """
)
async def validate_codes(request: ValidationRequest) -> ValidationResponse:
    """
    Validate ICD-10 and CPT code combinations.
    
    - **icd_codes**: List of ICD-10 diagnosis codes
    - **cpt_codes**: Optional list of CPT procedure codes
    - **patient_age**: Optional patient age for age-specific validation
    - **patient_gender**: Optional patient gender (M/F/O/U)
    """
    try:
        response = rule_validator_service.validate(request)
        return response
    
    except ValueError as e:
        logger.error(f"Validation error: {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )
    
    except Exception as e:
        logger.exception(f"Validation service error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred during validation"
        )


@router.post(
    "/icd-format",
    response_model=dict,
    summary="Validate ICD-10 code format only",
    description="Quick format validation for ICD-10 codes without full rule checking."
)
async def validate_icd_format(codes: list[str]):
    """
    Validate ICD-10 code format.
    
    - **codes**: List of ICD-10 codes to validate
    """
    import re
    pattern = re.compile(r'^[A-Z]\d{2}(\.\d{1,4})?$')
    
    results = {}
    for code in codes:
        code_upper = code.upper().strip()
        is_valid = bool(pattern.match(code_upper))
        results[code] = {
            "valid": is_valid,
            "normalized": code_upper if is_valid else None,
            "message": "Valid format" if is_valid else "Invalid ICD-10 format"
        }
    
    valid_count = sum(1 for r in results.values() if r["valid"])
    
    return {
        "results": results,
        "total": len(codes),
        "valid_count": valid_count,
        "invalid_count": len(codes) - valid_count
    }


@router.post(
    "/cpt-format",
    response_model=dict,
    summary="Validate CPT code format only",
    description="Quick format validation for CPT codes."
)
async def validate_cpt_format(codes: list[str]):
    """
    Validate CPT code format.
    
    - **codes**: List of CPT codes to validate
    """
    import re
    pattern = re.compile(r'^\d{5}(-\d{2})?$')
    
    results = {}
    for code in codes:
        code_stripped = code.strip()
        is_valid = bool(pattern.match(code_stripped))
        results[code] = {
            "valid": is_valid,
            "normalized": code_stripped if is_valid else None,
            "message": "Valid format" if is_valid else "Invalid CPT format"
        }
    
    valid_count = sum(1 for r in results.values() if r["valid"])
    
    return {
        "results": results,
        "total": len(codes),
        "valid_count": valid_count,
        "invalid_count": len(codes) - valid_count
    }


@router.get(
    "/rules",
    response_model=dict,
    summary="Get validation rules information",
    description="Returns information about the validation rules in use."
)
async def get_validation_rules():
    """Get information about validation rules."""
    service = rule_validator_service
    
    return {
        "rule_categories": [
            {
                "name": "Format Validation",
                "description": "Validates ICD-10 and CPT code formats",
                "examples": ["ICD-10: A00.0", "CPT: 99213"]
            },
            {
                "name": "Gender Consistency",
                "description": "Checks gender-specific code appropriateness",
                "male_only_count": len(service.male_only_codes),
                "female_only_count": len(service.female_only_codes)
            },
            {
                "name": "Age Consistency",
                "description": "Validates age-appropriate codes",
                "pediatric_code_count": len(service.pediatric_codes),
                "adult_only_count": len(service.adult_only_codes)
            },
            {
                "name": "Mutually Exclusive",
                "description": "Detects codes that should not appear together",
                "rule_count": len(service.mutually_exclusive)
            },
            {
                "name": "Required Combinations",
                "description": "Checks for codes that require other codes",
                "rule_count": len(service.required_combinations)
            },
            {
                "name": "CPT-ICD Compatibility",
                "description": "Validates procedure-diagnosis pairing",
                "rule_count": len(service.invalid_cpt_icd)
            }
        ],
        "version": "1.0.0"
    }
