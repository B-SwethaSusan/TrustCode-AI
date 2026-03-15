"""
MedDRA API Router - Medical Dictionary for Regulatory Activities term prediction endpoints.
"""
from typing import Optional
from fastapi import APIRouter, HTTPException, status
from loguru import logger

from app.models.schemas import (
    MedDRARequest,
    MedDRAResponse,
    MedDRATermPrediction,
    MedDRAHierarchy,
    BatchMedDRARequest,
    BatchMedDRAResponse,
    ErrorResponse
)
from app.services.meddra_predictor import meddra_predictor

router = APIRouter(prefix="/meddra", tags=["MedDRA"])


@router.post(
    "/predict",
    response_model=MedDRAResponse,
    responses={
        200: {"description": "Successful MedDRA term prediction"},
        400: {"model": ErrorResponse, "description": "Invalid request"},
        500: {"model": ErrorResponse, "description": "Internal server error"},
        503: {"model": ErrorResponse, "description": "MedDRA predictor not loaded"}
    },
    summary="Predict MedDRA terms from patient condition",
    description="""
    Analyze patient condition description and predict relevant MedDRA dictionary terms.
    
    Uses efficient transformer models (PubMedBERT, BioBERT, etc.) for semantic matching
    between clinical text and MedDRA terminology.
    
    The response includes:
    - Predicted MedDRA terms with confidence/accuracy scores
    - Semantic similarity scores
    - Full MedDRA hierarchy (SOC → HLGT → HLT → PT → LLT)
    - Optional synonyms for matched terms
    """
)
async def predict_meddra_terms(request: MedDRARequest) -> MedDRAResponse:
    """
    Predict MedDRA terms from patient condition.
    
    - **patient_condition**: Description of the patient's condition/symptoms
    - **top_k**: Number of top MedDRA predictions to return (default: 5)
    - **threshold**: Minimum confidence score for predictions (default: 0.3)
    - **include_hierarchy**: Include full MedDRA hierarchical structure (default: true)
    - **include_synonyms**: Include synonyms for matched terms (default: false)
    """
    if not meddra_predictor.is_loaded:
        # Try to load on-demand
        try:
            meddra_predictor.load()
        except Exception:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="MedDRA predictor not loaded. Please try again later."
            )
    
    try:
        result = meddra_predictor.predict(
            patient_condition=request.patient_condition,
            top_k=request.top_k,
            threshold=request.threshold,
            include_hierarchy=request.include_hierarchy,
            include_synonyms=request.include_synonyms
        )
        
        # Convert to response model
        predictions = []
        for pred in result['predictions']:
            hierarchy = None
            if pred.get('hierarchy'):
                h = pred['hierarchy']
                hierarchy = MedDRAHierarchy(
                    soc_code=h['soc_code'],
                    soc_name=h['soc_name'],
                    hlgt_code=h['hlgt_code'],
                    hlgt_name=h['hlgt_name'],
                    hlt_code=h['hlt_code'],
                    hlt_name=h['hlt_name'],
                    pt_code=h['pt_code'],
                    pt_name=h['pt_name']
                )
            
            predictions.append(MedDRATermPrediction(
                llt_code=pred['llt_code'],
                llt_name=pred['llt_name'],
                confidence=pred['confidence'],
                semantic_similarity=pred['semantic_similarity'],
                matched_text=pred['matched_text'],
                hierarchy=hierarchy,
                synonyms=pred.get('synonyms')
            ))
        
        return MedDRAResponse(
            predictions=predictions,
            processing_time_ms=result['processing_time_ms'],
            model_version=result['model_version'],
            transformer_model=result['transformer_model'],
            input_text=result['input_text'],
            num_terms_evaluated=result['num_terms_evaluated']
        )
        
    except ValueError as e:
        logger.error(f"Validation error: {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )
    
    except Exception as e:
        logger.exception(f"MedDRA prediction error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred during MedDRA term prediction"
        )


@router.post(
    "/predict/batch",
    response_model=BatchMedDRAResponse,
    responses={
        200: {"description": "Successful batch MedDRA prediction"},
        400: {"model": ErrorResponse, "description": "Invalid request"},
        500: {"model": ErrorResponse, "description": "Internal server error"}
    },
    summary="Batch predict MedDRA terms for multiple conditions",
    description="Process multiple patient conditions in a single request for efficiency."
)
async def batch_predict_meddra(request: BatchMedDRARequest) -> BatchMedDRAResponse:
    """
    Batch predict MedDRA terms for multiple patient conditions.
    
    - **conditions**: List of patient condition descriptions
    - **top_k**: Number of top predictions per condition
    - **threshold**: Minimum confidence threshold
    - **include_hierarchy**: Include MedDRA hierarchy
    """
    if not meddra_predictor.is_loaded:
        try:
            meddra_predictor.load()
        except Exception:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="MedDRA predictor not loaded"
            )
    
    try:
        batch_result = meddra_predictor.batch_predict(
            conditions=request.conditions,
            top_k=request.top_k,
            threshold=request.threshold,
            include_hierarchy=request.include_hierarchy
        )
        
        # Convert results to response models
        response_results = []
        for result in batch_result['results']:
            predictions = []
            for pred in result['predictions']:
                hierarchy = None
                if pred.get('hierarchy'):
                    h = pred['hierarchy']
                    hierarchy = MedDRAHierarchy(
                        soc_code=h['soc_code'],
                        soc_name=h['soc_name'],
                        hlgt_code=h['hlgt_code'],
                        hlgt_name=h['hlgt_name'],
                        hlt_code=h['hlt_code'],
                        hlt_name=h['hlt_name'],
                        pt_code=h['pt_code'],
                        pt_name=h['pt_name']
                    )
                
                predictions.append(MedDRATermPrediction(
                    llt_code=pred['llt_code'],
                    llt_name=pred['llt_name'],
                    confidence=pred['confidence'],
                    semantic_similarity=pred['semantic_similarity'],
                    matched_text=pred['matched_text'],
                    hierarchy=hierarchy,
                    synonyms=pred.get('synonyms')
                ))
            
            response_results.append(MedDRAResponse(
                predictions=predictions,
                processing_time_ms=result['processing_time_ms'],
                model_version=result['model_version'],
                transformer_model=result['transformer_model'],
                input_text=result['input_text'],
                num_terms_evaluated=result['num_terms_evaluated']
            ))
        
        return BatchMedDRAResponse(
            results=response_results,
            total_processing_time_ms=batch_result['total_processing_time_ms'],
            batch_size=batch_result['batch_size']
        )
        
    except Exception as e:
        logger.exception(f"Batch MedDRA prediction error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred during batch MedDRA prediction"
        )


@router.get(
    "/search/{code}",
    responses={
        200: {"description": "MedDRA term found"},
        404: {"model": ErrorResponse, "description": "Term not found"}
    },
    summary="Search MedDRA term by code",
    description="Look up a MedDRA term by its code (LLT, PT, HLT, HLGT, or SOC)."
)
async def search_by_code(code: str):
    """
    Search for a MedDRA term by code.
    
    - **code**: MedDRA code (LLT, PT, HLT, HLGT, or SOC code)
    """
    if not meddra_predictor.is_loaded:
        try:
            meddra_predictor.load()
        except Exception:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="MedDRA predictor not loaded"
            )
    
    term = meddra_predictor.search_by_code(code)
    
    if not term:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"MedDRA term with code '{code}' not found"
        )
    
    return term


@router.get(
    "/hierarchy/{pt_code}",
    responses={
        200: {"description": "MedDRA hierarchy found"},
        404: {"model": ErrorResponse, "description": "Term not found"}
    },
    summary="Get MedDRA hierarchy for a preferred term",
    description="Retrieve the full hierarchical structure for a MedDRA preferred term."
)
async def get_hierarchy(pt_code: str):
    """
    Get the full MedDRA hierarchy for a preferred term.
    
    - **pt_code**: MedDRA Preferred Term code
    
    Returns the complete hierarchy: SOC → HLGT → HLT → PT → LLT
    """
    if not meddra_predictor.is_loaded:
        try:
            meddra_predictor.load()
        except Exception:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="MedDRA predictor not loaded"
            )
    
    hierarchy = meddra_predictor.get_hierarchy(pt_code)
    
    if not hierarchy:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"MedDRA hierarchy for PT code '{pt_code}' not found"
        )
    
    return hierarchy


@router.get(
    "/models",
    summary="List available transformer models",
    description="Get list of supported transformer models for MedDRA term prediction."
)
async def list_models():
    """
    List available transformer models for MedDRA prediction.
    
    Returns information about supported models and their characteristics.
    """
    models_info = {
        "current_model": meddra_predictor.model_name,
        "current_model_path": meddra_predictor.get_model_path(),
        "available_models": {
            name: {
                "path": path,
                "description": _get_model_description(name)
            }
            for name, path in meddra_predictor.SUPPORTED_MODELS.items()
        }
    }
    return models_info


@router.get(
    "/stats",
    summary="Get MedDRA predictor statistics",
    description="Get statistics about the loaded MedDRA predictor."
)
async def get_stats():
    """
    Get MedDRA predictor statistics.
    
    Returns information about loaded terms, model status, etc.
    """
    return {
        "is_loaded": meddra_predictor.is_loaded,
        "num_terms": len(meddra_predictor.meddra_terms),
        "model_name": meddra_predictor.model_name,
        "model_path": meddra_predictor.get_model_path(),
        "device": meddra_predictor.device,
        "embeddings_computed": meddra_predictor.term_embeddings is not None,
        "embedding_dimensions": (
            meddra_predictor.term_embeddings.shape 
            if meddra_predictor.term_embeddings is not None 
            else None
        )
    }


@router.post(
    "/validate",
    summary="Validate MedDRA predictions with test cases",
    description="Calculate precision, recall, F1 and accuracy metrics using test cases."
)
async def validate_predictions(request: dict):
    """
    Validate MedDRA predictions against expected codes.
    
    Calculates accuracy, precision, recall, F1 metrics.
    """
    import time
    start_time = time.time()
    
    if not meddra_predictor.is_loaded:
        meddra_predictor.load()
    
    test_cases = request.get("test_cases", [])
    top_k = request.get("top_k", 5)
    threshold = request.get("threshold", 0.3)
    
    results = []
    total_hits_at_1 = 0
    total_hits_at_5 = 0
    all_precisions = []
    all_recalls = []
    all_confidences = []
    
    for case in test_cases:
        input_text = case.get("input_text", "")
        expected_codes = set(case.get("expected_codes", []))
        
        # Get predictions
        pred_result = meddra_predictor.predict(
            patient_condition=input_text,
            top_k=top_k,
            threshold=threshold,
            include_hierarchy=False,
            include_synonyms=False
        )
        
        predictions = pred_result.get("predictions", [])
        predicted_codes = [p["llt_code"] for p in predictions]
        predicted_confidences = [p["confidence"] for p in predictions]
        
        # Calculate metrics
        predicted_set = set(predicted_codes[:top_k])
        
        # Hit@1: Is the expected code in the top prediction?
        hit_at_1 = len(expected_codes & set(predicted_codes[:1])) > 0
        
        # Hit@5: Is the expected code in the top 5?
        hit_at_5 = len(expected_codes & set(predicted_codes[:5])) > 0
        
        # Precision: How many predicted codes are correct?
        true_positives = len(expected_codes & predicted_set)
        precision = true_positives / len(predicted_set) if predicted_set else 0
        
        # Recall: How many expected codes were found?
        recall = true_positives / len(expected_codes) if expected_codes else 0
        
        if hit_at_1:
            total_hits_at_1 += 1
        if hit_at_5:
            total_hits_at_5 += 1
        
        all_precisions.append(precision)
        all_recalls.append(recall)
        
        if predicted_confidences:
            all_confidences.append(predicted_confidences[0])
        
        results.append({
            "input_text": input_text[:100],
            "expected_codes": list(expected_codes),
            "predicted_codes": predicted_codes,
            "predicted_confidences": predicted_confidences,
            "hit_at_1": hit_at_1,
            "hit_at_5": hit_at_5,
            "precision": round(precision, 4),
            "recall": round(recall, 4)
        })
    
    # Calculate overall metrics
    n = len(test_cases)
    accuracy_at_1 = total_hits_at_1 / n if n > 0 else 0
    accuracy_at_5 = total_hits_at_5 / n if n > 0 else 0
    mean_precision = sum(all_precisions) / n if n > 0 else 0
    mean_recall = sum(all_recalls) / n if n > 0 else 0
    
    # F1 Score
    if mean_precision + mean_recall > 0:
        f1_score = 2 * (mean_precision * mean_recall) / (mean_precision + mean_recall)
    else:
        f1_score = 0
    
    processing_time = (time.time() - start_time) * 1000
    
    return {
        "accuracy_at_1": round(accuracy_at_1, 4),
        "accuracy_at_5": round(accuracy_at_5, 4),
        "mean_precision": round(mean_precision, 4),
        "mean_recall": round(mean_recall, 4),
        "f1_score": round(f1_score, 4),
        "results": results,
        "total_cases": n,
        "successful_predictions": total_hits_at_5,
        "mean_confidence": round(sum(all_confidences) / len(all_confidences), 4) if all_confidences else 0,
        "processing_time_ms": round(processing_time, 2)
    }


def _get_model_description(model_name: str) -> str:
    """Get description for a model."""
    descriptions = {
        "pubmedbert": "Microsoft's PubMedBERT - Pre-trained on PubMed abstracts and full text. Best for biomedical text.",
        "biobert": "BioBERT - Pre-trained on biomedical literature (PubMed + PMC). Good general biomedical model.",
        "clinicalbert": "Clinical BERT - Pre-trained on MIMIC-III clinical notes. Best for clinical narratives.",
        "sapbert": "SapBERT - Self-alignment pre-training for medical entity linking. Excellent for term matching.",
        "minilm": "MiniLM - Lightweight and fast sentence transformer. Good balance of speed and accuracy.",
        "mpnet": "MPNet - High-quality sentence embeddings. Excellent for semantic similarity."
    }
    return descriptions.get(model_name, "Transformer model for text embeddings")
