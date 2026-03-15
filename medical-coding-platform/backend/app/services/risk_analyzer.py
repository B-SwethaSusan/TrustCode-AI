"""
Risk Analysis Service - Anomaly Detection and Revenue Prediction.
"""
import os
import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
import joblib
from loguru import logger

from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
import xgboost as xgb

from app.models.schemas import (
    AuditRiskRequest,
    AuditRiskResponse,
    RiskFactor,
    RiskLevel
)
from app.config import settings


@dataclass
class ClaimFeatures:
    """Features extracted from a claim for risk analysis."""
    num_icd_codes: int
    num_cpt_codes: int
    claim_amount: float
    avg_claim_amount: float
    specialty_encoded: int
    patient_age: int
    length_of_stay: int
    high_value_codes: int
    chronic_conditions: int


class RiskAnalyzerService:
    """
    Service for audit risk assessment and revenue loss prediction.
    Uses Isolation Forest for anomaly detection and XGBoost for predictions.
    """
    
    def __init__(self):
        self.anomaly_detector: Optional[IsolationForest] = None
        self.revenue_predictor: Optional[xgb.XGBClassifier] = None
        self.scaler: Optional[StandardScaler] = None
        self.specialty_encoder: Optional[LabelEncoder] = None
        self._is_initialized = False
        
        # High-risk ICD codes (commonly audited)
        self.high_risk_codes = {
            'E11.65', 'I50.23', 'J44.1', 'N18.6', 'I13.0',
            'E11.21', 'E11.22', 'I25.10', 'J96.01', 'A41.9'
        }
        
        # Chronic condition indicators
        self.chronic_codes = {
            'E11', 'I10', 'I50', 'J44', 'N18', 'I25', 'F32', 'E78'
        }
        
        # Specialty average claims (for demo)
        self.specialty_averages = {
            'cardiology': 450.0,
            'internal_medicine': 250.0,
            'emergency': 800.0,
            'surgery': 1200.0,
            'primary_care': 150.0,
            'pulmonology': 350.0,
            'nephrology': 400.0,
            'default': 300.0
        }
        
        # Initialize models
        self._initialize_models()
    
    def _initialize_models(self):
        """Initialize or load ML models for risk analysis."""
        try:
            # Try to load existing models
            if os.path.exists(settings.anomaly_model_path):
                self.anomaly_detector = joblib.load(settings.anomaly_model_path)
                logger.info("Loaded anomaly detector from file")
            
            if os.path.exists(settings.revenue_model_path):
                self.revenue_predictor = joblib.load(settings.revenue_model_path)
                logger.info("Loaded revenue predictor from file")
            
            # Load scaler if exists
            scaler_path = settings.revenue_model_path.replace('.pkl', '_scaler.pkl')
            if os.path.exists(scaler_path):
                self.scaler = joblib.load(scaler_path)
        
        except Exception as e:
            logger.warning(f"Could not load saved models: {e}")
        
        # Initialize default models if not loaded
        if self.anomaly_detector is None:
            self._create_default_anomaly_detector()
        
        if self.revenue_predictor is None:
            self._create_default_revenue_predictor()
        
        if self.scaler is None:
            self.scaler = StandardScaler()
            # Fit with dummy data
            dummy_data = np.random.randn(100, 8)
            self.scaler.fit(dummy_data)
        
        # Initialize specialty encoder
        self.specialty_encoder = LabelEncoder()
        self.specialty_encoder.fit(list(self.specialty_averages.keys()))
        
        self._is_initialized = True
        logger.info("Risk analyzer initialized")
    
    def _create_default_anomaly_detector(self):
        """Create and fit a default anomaly detector."""
        self.anomaly_detector = IsolationForest(
            contamination=settings.anomaly_contamination,
            random_state=42,
            n_estimators=100,
            max_samples='auto'
        )
        
        # Fit with synthetic training data
        np.random.seed(42)
        n_samples = 1000
        
        # Generate normal claim patterns
        normal_data = np.column_stack([
            np.random.randint(1, 8, n_samples),      # num_icd_codes
            np.random.randint(1, 5, n_samples),      # num_cpt_codes
            np.random.lognormal(5.5, 0.8, n_samples), # claim_amount
            np.random.uniform(200, 500, n_samples),   # avg_claim_amount
            np.random.randint(0, 7, n_samples),       # specialty_encoded
            np.random.normal(55, 18, n_samples),      # patient_age
            np.random.poisson(2, n_samples),          # length_of_stay
            np.random.randint(0, 3, n_samples),       # high_value_codes
        ])
        
        self.anomaly_detector.fit(normal_data)
        logger.info("Created default anomaly detector")
    
    def _create_default_revenue_predictor(self):
        """Create and fit a default revenue predictor."""
        self.revenue_predictor = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=42,
            use_label_encoder=False,
            eval_metric='logloss'
        )
        
        # Fit with synthetic training data
        np.random.seed(42)
        n_samples = 1000
        
        X = np.column_stack([
            np.random.randint(1, 8, n_samples),
            np.random.randint(1, 5, n_samples),
            np.random.lognormal(5.5, 0.8, n_samples),
            np.random.uniform(200, 500, n_samples),
            np.random.randint(0, 7, n_samples),
            np.random.normal(55, 18, n_samples),
            np.random.poisson(2, n_samples),
            np.random.randint(0, 3, n_samples),
        ])
        
        # Generate labels (risk levels: 0=low, 1=medium, 2=high)
        y = np.random.choice([0, 1, 2], n_samples, p=[0.6, 0.3, 0.1])
        
        self.revenue_predictor.fit(X, y)
        logger.info("Created default revenue predictor")
    
    def analyze_risk(self, request: AuditRiskRequest) -> AuditRiskResponse:
        """
        Analyze audit risk and revenue impact for a claim.
        
        Args:
            request: Audit risk request with claim details
            
        Returns:
            AuditRiskResponse with risk assessment
        """
        logger.info(f"Analyzing risk for {len(request.icd_codes)} ICD codes")
        
        # Extract features
        features = self._extract_features(request)
        feature_vector = self._features_to_vector(features)
        
        # Scale features
        feature_scaled = self.scaler.transform(feature_vector.reshape(1, -1))
        
        # Anomaly detection
        anomaly_score = self.anomaly_detector.decision_function(feature_scaled)[0]
        is_anomaly = self.anomaly_detector.predict(feature_scaled)[0] == -1
        
        # Revenue risk prediction
        risk_proba = self.revenue_predictor.predict_proba(feature_scaled)[0]
        risk_class = np.argmax(risk_proba)
        
        # Calculate composite risk score
        risk_score = self._calculate_risk_score(
            anomaly_score, risk_proba, features, request
        )
        
        # Determine risk level
        risk_level = self._determine_risk_level(risk_score)
        
        # Identify risk factors
        risk_factors = self._identify_risk_factors(features, request, risk_score)
        
        # Estimate revenue impact
        revenue_impact = self._estimate_revenue_impact(
            request.claim_amount or 0,
            risk_score,
            features
        )
        
        # Generate recommendations
        recommendations = self._generate_recommendations(
            risk_factors, risk_level, request
        )
        
        # Calculate confidence
        confidence = self._calculate_confidence(risk_proba, features)
        
        response = AuditRiskResponse(
            risk_score=round(risk_score, 3),
            risk_level=risk_level,
            anomaly_detected=is_anomaly,
            risk_factors=risk_factors,
            estimated_revenue_impact=round(revenue_impact, 2) if revenue_impact else None,
            recommendations=recommendations,
            confidence=round(confidence, 3)
        )
        
        logger.info(f"Risk analysis complete: score={risk_score:.3f}, level={risk_level}")
        
        return response
    
    def _extract_features(self, request: AuditRiskRequest) -> ClaimFeatures:
        """Extract features from the audit request."""
        specialty = (request.provider_specialty or 'default').lower().replace(' ', '_')
        avg_amount = self.specialty_averages.get(specialty, self.specialty_averages['default'])
        
        # Count high-risk codes
        high_value = sum(1 for code in request.icd_codes if code in self.high_risk_codes)
        
        # Count chronic conditions
        chronic = sum(
            1 for code in request.icd_codes 
            if any(code.startswith(c) for c in self.chronic_codes)
        )
        
        return ClaimFeatures(
            num_icd_codes=len(request.icd_codes),
            num_cpt_codes=len(request.cpt_codes) if request.cpt_codes else 0,
            claim_amount=request.claim_amount or avg_amount,
            avg_claim_amount=avg_amount,
            specialty_encoded=self._encode_specialty(specialty),
            patient_age=request.patient_age or 50,
            length_of_stay=request.length_of_stay or 0,
            high_value_codes=high_value,
            chronic_conditions=chronic
        )
    
    def _features_to_vector(self, features: ClaimFeatures) -> np.ndarray:
        """Convert features to numpy vector."""
        return np.array([
            features.num_icd_codes,
            features.num_cpt_codes,
            features.claim_amount,
            features.avg_claim_amount,
            features.specialty_encoded,
            features.patient_age,
            features.length_of_stay,
            features.high_value_codes,
        ])
    
    def _encode_specialty(self, specialty: str) -> int:
        """Encode specialty to integer."""
        try:
            return self.specialty_encoder.transform([specialty])[0]
        except ValueError:
            return self.specialty_encoder.transform(['default'])[0]
    
    def _calculate_risk_score(
        self,
        anomaly_score: float,
        risk_proba: np.ndarray,
        features: ClaimFeatures,
        request: AuditRiskRequest
    ) -> float:
        """Calculate composite risk score (0-1)."""
        # Normalize anomaly score to 0-1 (lower is more anomalous)
        anomaly_risk = 1 - (anomaly_score + 0.5) / 1.0
        anomaly_risk = np.clip(anomaly_risk, 0, 1)
        
        # ML model risk (weighted by class)
        ml_risk = risk_proba[1] * 0.5 + risk_proba[2] * 1.0
        
        # Rule-based risk factors
        rule_risk = 0.0
        
        # High claim amount relative to specialty average
        if features.claim_amount > features.avg_claim_amount * 2:
            rule_risk += 0.2
        
        # Too many diagnosis codes
        if features.num_icd_codes > 10:
            rule_risk += 0.15
        
        # High-risk codes present
        if features.high_value_codes > 0:
            rule_risk += 0.1 * min(features.high_value_codes, 3)
        
        # Composite score
        risk_score = (
            0.3 * anomaly_risk +
            0.4 * ml_risk +
            0.3 * min(rule_risk, 1.0)
        )
        
        return float(np.clip(risk_score, 0, 1))
    
    def _determine_risk_level(self, risk_score: float) -> RiskLevel:
        """Determine risk level from score."""
        if risk_score < 0.25:
            return RiskLevel.LOW
        elif risk_score < 0.50:
            return RiskLevel.MEDIUM
        elif risk_score < 0.75:
            return RiskLevel.HIGH
        else:
            return RiskLevel.CRITICAL
    
    def _identify_risk_factors(
        self,
        features: ClaimFeatures,
        request: AuditRiskRequest,
        risk_score: float
    ) -> List[RiskFactor]:
        """Identify contributing risk factors."""
        factors = []
        
        # Claim amount risk
        if features.claim_amount > features.avg_claim_amount * 1.5:
            ratio = features.claim_amount / features.avg_claim_amount
            factors.append(RiskFactor(
                factor="High Claim Amount",
                impact=min(0.3, (ratio - 1) * 0.1),
                description=f"Claim amount is {ratio:.1f}x the specialty average"
            ))
        
        # Code count risk
        if features.num_icd_codes > 8:
            factors.append(RiskFactor(
                factor="High Diagnosis Count",
                impact=0.15,
                description=f"{features.num_icd_codes} diagnosis codes may trigger audit"
            ))
        
        # High-value codes
        if features.high_value_codes > 0:
            factors.append(RiskFactor(
                factor="High-Risk Diagnosis Codes",
                impact=0.1 * features.high_value_codes,
                description=f"{features.high_value_codes} commonly audited diagnosis code(s)"
            ))
        
        # Length of stay
        if features.length_of_stay > 5:
            factors.append(RiskFactor(
                factor="Extended Length of Stay",
                impact=0.15,
                description=f"LOS of {features.length_of_stay} days may require documentation review"
            ))
        
        # Multiple chronic conditions
        if features.chronic_conditions >= 3:
            factors.append(RiskFactor(
                factor="Multiple Chronic Conditions",
                impact=0.1,
                description="Complex patient with multiple chronic conditions"
            ))
        
        # Sort by impact
        factors.sort(key=lambda x: x.impact, reverse=True)
        
        return factors[:5]
    
    def _estimate_revenue_impact(
        self,
        claim_amount: float,
        risk_score: float,
        features: ClaimFeatures
    ) -> Optional[float]:
        """Estimate potential revenue impact."""
        if claim_amount <= 0:
            return None
        
        # Base impact as percentage of claim
        base_impact_pct = risk_score * 0.3  # Max 30% impact
        
        # Adjust for high-risk codes
        if features.high_value_codes > 0:
            base_impact_pct *= 1.2
        
        return claim_amount * base_impact_pct
    
    def _generate_recommendations(
        self,
        risk_factors: List[RiskFactor],
        risk_level: RiskLevel,
        request: AuditRiskRequest
    ) -> List[str]:
        """Generate risk mitigation recommendations."""
        recommendations = []
        
        # High risk recommendations
        if risk_level in [RiskLevel.HIGH, RiskLevel.CRITICAL]:
            recommendations.append(
                "Consider pre-billing audit review before submission"
            )
            recommendations.append(
                "Ensure documentation supports medical necessity for all codes"
            )
        
        # Factor-specific recommendations
        for factor in risk_factors[:3]:
            if "Claim Amount" in factor.factor:
                recommendations.append(
                    "Document justification for charges above typical amounts"
                )
            elif "Diagnosis Count" in factor.factor:
                recommendations.append(
                    "Prioritize primary diagnoses; ensure all codes are medically necessary"
                )
            elif "High-Risk" in factor.factor:
                recommendations.append(
                    "Ensure complete documentation for commonly audited diagnosis codes"
                )
            elif "Length of Stay" in factor.factor:
                recommendations.append(
                    "Document medical necessity for extended hospitalization"
                )
        
        # General recommendations
        if len(recommendations) < 2:
            recommendations.append(
                "Maintain thorough documentation linking diagnoses to services"
            )
        
        # Remove duplicates while preserving order
        seen = set()
        unique_recommendations = []
        for rec in recommendations:
            if rec not in seen:
                seen.add(rec)
                unique_recommendations.append(rec)
        
        return unique_recommendations[:5]
    
    def _calculate_confidence(
        self,
        risk_proba: np.ndarray,
        features: ClaimFeatures
    ) -> float:
        """Calculate confidence in the risk assessment."""
        # Base confidence from model probability spread
        max_prob = np.max(risk_proba)
        prob_confidence = max_prob
        
        # Adjust for data completeness
        completeness = 1.0
        if features.claim_amount == features.avg_claim_amount:
            completeness -= 0.1  # Missing claim amount
        if features.length_of_stay == 0:
            completeness -= 0.05
        
        return float(np.clip(prob_confidence * completeness, 0.5, 0.95))
    
    def train_on_historical_data(
        self,
        claims_data: np.ndarray,
        risk_labels: np.ndarray
    ):
        """
        Train models on historical claims data.
        
        Args:
            claims_data: Feature matrix (n_samples, n_features)
            risk_labels: Risk level labels (0=low, 1=medium, 2=high)
        """
        logger.info(f"Training on {len(claims_data)} historical claims")
        
        # Fit scaler
        self.scaler = StandardScaler()
        claims_scaled = self.scaler.fit_transform(claims_data)
        
        # Train anomaly detector
        self.anomaly_detector = IsolationForest(
            contamination=settings.anomaly_contamination,
            random_state=42,
            n_estimators=100
        )
        self.anomaly_detector.fit(claims_scaled)
        
        # Train revenue predictor
        self.revenue_predictor = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=42,
            use_label_encoder=False,
            eval_metric='logloss'
        )
        self.revenue_predictor.fit(claims_scaled, risk_labels)
        
        # Save models
        self._save_models()
        
        logger.info("Model training complete")
    
    def _save_models(self):
        """Save trained models to disk."""
        os.makedirs(os.path.dirname(settings.anomaly_model_path), exist_ok=True)
        
        joblib.dump(self.anomaly_detector, settings.anomaly_model_path)
        joblib.dump(self.revenue_predictor, settings.revenue_model_path)
        joblib.dump(
            self.scaler, 
            settings.revenue_model_path.replace('.pkl', '_scaler.pkl')
        )
        
        logger.info("Models saved to disk")


# Service instance
risk_analyzer_service = RiskAnalyzerService()
