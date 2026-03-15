"""
API Routers module.
"""
from app.routers.predict import router as predict_router
from app.routers.validate import router as validate_router
from app.routers.audit import router as audit_router
from app.routers.meddra import router as meddra_router

__all__ = ["predict_router", "validate_router", "audit_router", "meddra_router"]
