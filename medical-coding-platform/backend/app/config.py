"""
Medical Coding Platform - Backend Configuration
"""
import os
from typing import List, Optional
from pydantic_settings import BaseSettings
from pydantic import Field
from functools import lru_cache


class Settings(BaseSettings):
    """Application configuration settings."""
    
    model_config = {
        "protected_namespaces": (),
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "case_sensitive": False,
    }
    
    # Application
    app_name: str = Field(default="Medical Coding Intelligence Platform")
    app_version: str = Field(default="1.0.0")
    debug: bool = Field(default=False)
    log_level: str = Field(default="INFO")
    
    # API Settings
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000)
    api_workers: int = Field(default=4)
    cors_origins: str = Field(default="http://localhost:8501,http://localhost:3000")
    
    # Model Settings
    model_path: str = Field(default="./models/icd10_model_inference.pt")
    model_name: str = Field(default="emilyalsentzer/Bio_ClinicalBERT")
    max_sequence_length: int = Field(default=512)
    batch_size: int = Field(default=16)
    num_labels: int = Field(default=500)
    prediction_threshold: float = Field(default=0.3)
    top_k_predictions: int = Field(default=10)
    
    # Risk Module Settings
    anomaly_contamination: float = Field(default=0.1)
    revenue_model_path: str = Field(default="./models/revenue_model.pkl")
    anomaly_model_path: str = Field(default="./models/anomaly_model.pkl")
    
    # Data Paths
    data_dir: str = Field(default="./data")
    icd10_codes_path: str = Field(default="./data/icd10_codes.csv")
    cpt_codes_path: str = Field(default="./data/cpt_codes.csv")
    rules_path: str = Field(default="./data/validation_rules.json")
    
    # Security Settings
    api_key_enabled: bool = Field(default=True)
    api_keys: str = Field(default="mcip-dev-key-2026,mcip-prod-key-2026")
    rate_limit_per_minute: int = Field(default=100)
    
    # Caching
    cache_ttl_seconds: int = Field(default=300)
    cache_max_size: int = Field(default=1000)
    
    @property
    def cors_origins_list(self) -> List[str]:
        """Parse CORS origins as list."""
        return [origin.strip() for origin in self.cors_origins.split(",")]
    
    @property
    def api_keys_list(self) -> List[str]:
        """Parse API keys as list."""
        return [k.strip() for k in self.api_keys.split(",") if k.strip()]


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()


# Export settings instance
settings = get_settings()
