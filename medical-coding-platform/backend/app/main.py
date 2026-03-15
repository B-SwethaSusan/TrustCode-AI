"""
Medical Coding Intelligence Platform - FastAPI Application

Main entry point for the backend API.
"""
import os
from contextlib import asynccontextmanager
from datetime import datetime

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from loguru import logger

from app.config import settings
from app.utils.logging_config import setup_logging
from app.models.ml_models import model_manager
from app.models.schemas import HealthCheckResponse, ErrorResponse
from app.routers import predict_router, validate_router, audit_router, meddra_router
from app.services.meddra_predictor import meddra_predictor
from app.middleware.security import APIKeyMiddleware, RateLimitMiddleware


# Setup logging
setup_logging()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan handler.
    Handles startup and shutdown events.
    """
    # Startup
    logger.info("=" * 60)
    logger.info(f"Starting {settings.app_name} v{settings.app_version}")
    logger.info("=" * 60)
    
    # Create necessary directories
    os.makedirs("logs", exist_ok=True)
    os.makedirs(settings.data_dir, exist_ok=True)
    os.makedirs(os.path.dirname(settings.model_path), exist_ok=True)
    
    # Load ICD-10 ML model
    logger.info("Loading ICD-10 ML model...")
    try:
        model_manager.load_model()
        logger.info(f"Model loaded successfully. {model_manager.get_num_labels()} labels available.")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        logger.warning("API will run in degraded mode without prediction capability")
    
    # Load MedDRA predictor
    logger.info("Loading MedDRA predictor...")
    try:
        meddra_predictor.load()
        logger.info(f"MedDRA predictor loaded with {len(meddra_predictor.meddra_terms)} terms.")
    except Exception as e:
        logger.error(f"Failed to load MedDRA predictor: {e}")
        logger.warning("MedDRA prediction will be unavailable until loaded on-demand")
    
    logger.info("Application startup complete")
    
    yield
    
    # Shutdown
    logger.info("Shutting down application...")
    logger.info("Application shutdown complete")


# Create FastAPI application
app = FastAPI(
    title=settings.app_name,
    description="""
    ## AI-Powered Medical Coding & Revenue Intelligence Platform
    
    This platform provides:
    
    * **ICD-10 Code Prediction**: Predict diagnosis codes from clinical text using ClinicalBERT
    * **MedDRA Term Prediction**: Map patient conditions to MedDRA dictionary terms using transformer models
    * **Code Validation**: Validate ICD-10 and CPT code combinations with rule-based checks
    * **Audit Risk Assessment**: Analyze claims for audit risk using ML-based anomaly detection
    
    ### Features
    
    - Multi-label classification for ICD-10 codes
    - MedDRA term matching with semantic similarity using PubMedBERT/BioBERT
    - Full MedDRA hierarchy support (SOC → HLGT → HLT → PT → LLT)
    - Confidence scores and text highlighting
    - Gender and age-specific code validation
    - Mutually exclusive code detection
    - Revenue impact estimation
    - Risk mitigation recommendations
    
    ### Technology Stack
    
    - ClinicalBERT / BioBERT for NLP
    - PubMedBERT for MedDRA term prediction
    - Isolation Forest for anomaly detection
    - XGBoost for risk classification
    - FastAPI for high-performance API
    """,
    version=settings.app_version,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    lifespan=lifespan
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# API Key authentication
app.add_middleware(APIKeyMiddleware)

# Rate limiting
app.add_middleware(
    RateLimitMiddleware,
    max_requests=settings.rate_limit_per_minute,
    window_seconds=60,
)


# Exception handlers
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Handle request validation errors."""
    logger.warning(f"Validation error: {exc.errors()}")
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "error": "Validation Error",
            "message": "Invalid request parameters",
            "detail": exc.errors(),
            "timestamp": datetime.utcnow().isoformat()
        }
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """Handle general exceptions."""
    logger.error(f"Unhandled {type(exc).__name__} on {request.method} {request.url.path}")
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "Internal Server Error",
            "message": "An unexpected error occurred. Please contact support if the issue persists.",
            "error_code": "INTERNAL_ERROR",
            "timestamp": datetime.utcnow().isoformat()
        }
    )


# Include routers
app.include_router(predict_router)
app.include_router(validate_router)
app.include_router(audit_router)
app.include_router(meddra_router)


# Health check endpoint
@app.get(
    "/health",
    response_model=HealthCheckResponse,
    tags=["Health"],
    summary="Health check endpoint",
    description="Returns the health status of the API and its components."
)
async def health_check() -> HealthCheckResponse:
    """
    Health check endpoint.
    
    Returns status of all system components.
    """
    return HealthCheckResponse(
        status="healthy" if model_manager.is_loaded else "degraded",
        version=settings.app_version,
        model_loaded=model_manager.is_loaded,
        timestamp=datetime.utcnow(),
        components={
            "api": "healthy",
            "model": "healthy" if model_manager.is_loaded else "not_loaded",
            "meddra_predictor": "healthy" if meddra_predictor.is_loaded else "not_loaded",
            "validation_engine": "healthy",
            "risk_analyzer": "healthy"
        }
    )


@app.get(
    "/",
    tags=["Root"],
    summary="API root endpoint",
    description="Returns basic API information."
)
async def root():
    """Root endpoint with API information."""
    return {
        "name": settings.app_name,
        "version": settings.app_version,
        "status": "running",
        "docs": "/docs",
        "health": "/health"
    }


@app.get(
    "/info",
    tags=["Info"],
    summary="API information",
    description="Returns detailed API information and capabilities."
)
async def api_info():
    """Get detailed API information."""
    return {
        "name": settings.app_name,
        "version": settings.app_version,
        "description": "AI-Powered Medical Coding & Revenue Intelligence Platform",
        "capabilities": {
            "prediction": {
                "enabled": model_manager.is_loaded,
                "model": settings.model_name,
                "num_labels": model_manager.get_num_labels() if model_manager.is_loaded else 0,
                "max_sequence_length": settings.max_sequence_length
            },
            "validation": {
                "enabled": True,
                "icd10_validation": True,
                "cpt_validation": True,
                "gender_rules": True,
                "age_rules": True
            },
            "risk_analysis": {
                "enabled": True,
                "anomaly_detection": True,
                "revenue_prediction": True
            }
        },
        "endpoints": {
            "prediction": "/predict-codes",
            "validation": "/validate-codes",
            "audit_risk": "/audit-risk",
            "health": "/health",
            "docs": "/docs"
        }
    }


# Main entry point for development
if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "app.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.debug,
        workers=1 if settings.debug else settings.api_workers
    )
