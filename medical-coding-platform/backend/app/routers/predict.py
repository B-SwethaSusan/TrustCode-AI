"""
Prediction API Router - ICD-10 code prediction endpoints.
"""
from typing import List
from fastapi import APIRouter, HTTPException, status
from loguru import logger

from app.models.schemas import (
    PredictionRequest,
    PredictionResponse,
    BatchPredictionRequest,
    BatchPredictionResponse,
    ValidationMetricsRequest,
    ValidationMetricsResponse,
    PredictionResult,
    ErrorResponse
)
from app.services.icd_predictor import icd_predictor_service
from app.models.ml_models import model_manager
from app.utils.cache import prediction_cache

router = APIRouter(prefix="/predict", tags=["Prediction"])


@router.post(
    "-codes",
    response_model=PredictionResponse,
    responses={
        200: {"description": "Successful prediction"},
        400: {"model": ErrorResponse, "description": "Invalid request"},
        500: {"model": ErrorResponse, "description": "Internal server error"},
        503: {"model": ErrorResponse, "description": "Model not loaded"}
    },
    summary="Predict ICD-10 codes from clinical text",
    description="""
    Analyze clinical text and predict relevant ICD-10 diagnosis codes.
    
    The model returns top-K predictions with confidence scores above the threshold.
    Optionally, attention weights can be returned to highlight influential text spans.
    """
)
async def predict_codes(request: PredictionRequest) -> PredictionResponse:
    """
    Predict ICD-10 codes from clinical text.
    
    - **clinical_text**: The clinical note or documentation to analyze
    - **top_k**: Number of top predictions to return (default: 10)
    - **threshold**: Minimum confidence score for predictions (default: 0.3)
    - **include_attention**: Include text highlights (default: false)
    """
    if not model_manager.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded. Please try again later."
        )
    
    try:
        response = icd_predictor_service.predict_codes(request)
        return response
    
    except ValueError as e:
        logger.error(f"Validation error: {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )
    
    except Exception as e:
        logger.exception(f"Prediction error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred during prediction"
        )


@router.post(
    "-codes/batch",
    response_model=BatchPredictionResponse,
    responses={
        200: {"description": "Successful batch prediction"},
        400: {"model": ErrorResponse, "description": "Invalid request"},
        500: {"model": ErrorResponse, "description": "Internal server error"}
    },
    summary="Batch predict ICD-10 codes for multiple texts",
    description="Process multiple clinical texts in a single request for efficiency."
)
async def batch_predict_codes(request: BatchPredictionRequest) -> BatchPredictionResponse:
    """
    Batch prediction for multiple clinical texts.
    
    - **texts**: List of clinical texts to analyze (max 100)
    - **top_k**: Number of top predictions per text
    - **threshold**: Minimum confidence score
    """
    if not model_manager.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded"
        )
    
    try:
        response = icd_predictor_service.batch_predict(request)
        return response
    
    except Exception as e:
        logger.exception(f"Batch prediction error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred during batch prediction"
        )


@router.get(
    "/available-codes",
    response_model=dict,
    summary="Get available ICD-10 codes",
    description="Returns the list of all ICD-10 codes the model can predict."
)
async def get_available_codes():
    """Get list of available ICD-10 codes."""
    if not model_manager.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded"
        )
    
    codes = icd_predictor_service.get_available_codes()
    descriptions = {
        code: model_manager.code_descriptions.get(code, "")
        for code in codes
    }
    
    return {
        "total_codes": len(codes),
        "codes": codes,
        "descriptions": descriptions
    }


@router.get(
    "/code/{code}",
    response_model=dict,
    summary="Get ICD-10 code information",
    description="Returns detailed information about a specific ICD-10 code."
)
async def get_code_info(code: str):
    """Get information about a specific ICD-10 code."""
    code = code.upper()
    
    description = icd_predictor_service.get_code_description(code)
    
    if description is None:
        # Still return info even if not in our model
        return {
            "code": code,
            "description": "Code not in model vocabulary",
            "in_model": False
        }
    
    return {
        "code": code,
        "description": description,
        "in_model": True,
        "category": model_manager._get_code_category(code) if hasattr(model_manager, '_get_code_category') else None
    }


@router.post(
    "/validate-outputs",
    response_model=ValidationMetricsResponse,
    summary="Validate prediction outputs against expected codes",
    description="""
    Run test cases against the ICD-10 prediction model and compute accuracy metrics.
    Returns precision, recall, F1, and per-case results for quality assurance.
    """
)
async def validate_prediction_outputs(request: ValidationMetricsRequest) -> ValidationMetricsResponse:
    """
    Validate model outputs against known-correct codes.
    
    - **test_cases**: List of {input_text, expected_codes, description}
    - **top_k**: Top-K predictions to evaluate
    - **threshold**: Minimum confidence threshold
    """
    if not model_manager.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded"
        )
    
    import time
    start_time = time.time()
    
    results: List[PredictionResult] = []
    total_hit_1 = 0
    total_hit_5 = 0
    total_precision = 0.0
    total_recall = 0.0
    total_confidence = 0.0
    successful = 0
    
    for tc in request.test_cases:
        pred_request = PredictionRequest(
            clinical_text=tc.input_text,
            top_k=request.top_k,
            threshold=request.threshold,
        )
        response = icd_predictor_service.predict_codes(pred_request)
        
        predicted_codes = [p.code for p in response.predictions]
        predicted_confidences = [p.confidence for p in response.predictions]
        expected_set = set(tc.expected_codes)
        predicted_set = set(predicted_codes)
        
        hit_1 = bool(predicted_codes and predicted_codes[0] in expected_set)
        hit_5 = bool(predicted_set & expected_set)
        
        tp = len(predicted_set & expected_set)
        precision = tp / len(predicted_set) if predicted_set else 0.0
        recall = tp / len(expected_set) if expected_set else 0.0
        
        total_hit_1 += int(hit_1)
        total_hit_5 += int(hit_5)
        total_precision += precision
        total_recall += recall
        if predicted_confidences:
            total_confidence += predicted_confidences[0]
        if hit_5:
            successful += 1
        
        results.append(PredictionResult(
            input_text=tc.input_text,
            expected_codes=tc.expected_codes,
            predicted_codes=predicted_codes,
            predicted_confidences=predicted_confidences,
            hit_at_1=hit_1,
            hit_at_5=hit_5,
            precision=round(precision, 4),
            recall=round(recall, 4),
        ))
    
    n = len(request.test_cases)
    mean_prec = total_precision / n if n else 0
    mean_rec = total_recall / n if n else 0
    f1 = 2 * mean_prec * mean_rec / (mean_prec + mean_rec) if (mean_prec + mean_rec) > 0 else 0
    
    processing_time = (time.time() - start_time) * 1000
    
    return ValidationMetricsResponse(
        accuracy_at_1=round(total_hit_1 / n, 4) if n else 0,
        accuracy_at_5=round(total_hit_5 / n, 4) if n else 0,
        mean_precision=round(mean_prec, 4),
        mean_recall=round(mean_rec, 4),
        f1_score=round(f1, 4),
        results=results,
        total_cases=n,
        successful_predictions=successful,
        mean_confidence=round(total_confidence / n, 4) if n else 0,
        processing_time_ms=round(processing_time, 2),
    )


@router.get(
    "/cache-stats",
    summary="Get prediction cache statistics",
    description="Returns hit rate, size, and TTL info for the prediction cache."
)
async def get_cache_stats():
    """Get prediction cache statistics."""
    return prediction_cache.stats
