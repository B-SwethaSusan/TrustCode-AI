"""
ICD-10 Prediction Service.
"""
import time
from typing import List, Optional, Tuple, Dict
from loguru import logger
from app.models.ml_models import model_manager
from app.models.schemas import (
    PredictionRequest,
    PredictionResponse,
    CodePrediction,
    TextHighlight,
    BatchPredictionRequest,
    BatchPredictionResponse
)
from app.config import settings
from app.utils.cache import prediction_cache, PredictionCache


class ICDPredictorService:
    """
    Service for ICD-10 code prediction from clinical text.
    """
    
    def __init__(self):
        self.model_manager = model_manager
        self._model_version = settings.app_version
    
    def predict_codes(self, request: PredictionRequest) -> PredictionResponse:
        """
        Predict ICD-10 codes for clinical text.
        
        Args:
            request: Prediction request with clinical text
            
        Returns:
            PredictionResponse with predicted codes
        """
        start_time = time.time()
        
        logger.info(f"Processing prediction request (text_length={len(request.clinical_text)}, top_k={request.top_k}, threshold={request.threshold})")
        
        # Check cache
        cache_key = PredictionCache._make_key(
            "icd", request.clinical_text,
            top_k=request.top_k, threshold=request.threshold
        )
        cached = prediction_cache.get(cache_key)
        if cached is not None:
            logger.info("Returning cached prediction result")
            return cached
        
        try:
            # Get predictions from model
            predictions, attention_highlights = self.model_manager.predict(
                text=request.clinical_text,
                top_k=request.top_k,
                threshold=request.threshold,
                return_attention=request.include_attention
            )
            
            # Convert to response format
            code_predictions = [
                CodePrediction(
                    code=pred['code'],
                    description=pred['description'],
                    confidence=pred['confidence'],
                    category=pred.get('category')
                )
                for pred in predictions
            ]
            
            # Process attention highlights
            text_highlights = None
            if attention_highlights:
                text_highlights = [
                    TextHighlight(
                        text=h['text'],
                        start=h['start'],
                        end=h['end'],
                        weight=h['weight']
                    )
                    for h in attention_highlights
                ]
            
            processing_time = (time.time() - start_time) * 1000
            
            # Estimate input length in tokens
            input_length = len(request.clinical_text.split())
            
            response = PredictionResponse(
                predictions=code_predictions,
                processing_time_ms=round(processing_time, 2),
                model_version=self._model_version,
                text_highlights=text_highlights,
                input_length=input_length
            )
            
            logger.info(
                f"Prediction completed: {len(code_predictions)} codes, "
                f"{processing_time:.2f}ms"
            )
            
            # Cache the result
            prediction_cache.set(cache_key, response)
            
            return response
            
        except Exception as e:
            logger.error(f"Prediction error: {type(e).__name__}: {e}")
            raise ValueError(f"Prediction failed: {type(e).__name__}") from e
    
    def batch_predict(self, request: BatchPredictionRequest) -> BatchPredictionResponse:
        """
        Batch prediction for multiple texts.
        
        Args:
            request: Batch prediction request
            
        Returns:
            BatchPredictionResponse with all predictions
        """
        start_time = time.time()
        
        logger.info(f"Processing batch prediction: {len(request.texts)} texts")
        
        try:
            # Get batch predictions
            all_predictions = self.model_manager.batch_predict(
                texts=request.texts,
                top_k=request.top_k,
                threshold=request.threshold
            )
            
            # Convert to response format
            results = []
            for i, predictions in enumerate(all_predictions):
                code_predictions = [
                    CodePrediction(
                        code=pred['code'],
                        description=pred['description'],
                        confidence=pred['confidence'],
                        category=pred.get('category')
                    )
                    for pred in predictions
                ]
                
                results.append(PredictionResponse(
                    predictions=code_predictions,
                    processing_time_ms=0,  # Will be updated
                    model_version=self._model_version,
                    text_highlights=None,
                    input_length=len(request.texts[i].split())
                ))
            
            total_time = (time.time() - start_time) * 1000
            
            # Update individual processing times
            avg_time = total_time / len(results) if results else 0
            for result in results:
                result.processing_time_ms = round(avg_time, 2)
            
            response = BatchPredictionResponse(
                results=results,
                total_processing_time_ms=round(total_time, 2),
                batch_size=len(request.texts)
            )
            
            logger.info(
                f"Batch prediction completed: {len(results)} results, "
                f"{total_time:.2f}ms total"
            )
            
            return response
            
        except Exception as e:
            logger.error(f"Batch prediction error: {type(e).__name__}: {e}")
            raise ValueError(f"Batch prediction failed: {type(e).__name__}") from e
    
    def get_available_codes(self) -> List[str]:
        """Get list of all available ICD-10 codes."""
        return self.model_manager.get_all_codes()
    
    def get_code_description(self, code: str) -> Optional[str]:
        """Get description for an ICD-10 code."""
        return self.model_manager.code_descriptions.get(code)


# Service instance
icd_predictor_service = ICDPredictorService()
