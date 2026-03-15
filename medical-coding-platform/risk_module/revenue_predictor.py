"""
Revenue Prediction Module

Uses machine learning to predict revenue loss risk and
estimate potential financial impact of coding issues.
"""
import numpy as np
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass
from enum import Enum
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler, LabelEncoder
import xgboost as xgb
import joblib
import os


class RevenueLossRisk(Enum):
    """Revenue loss risk levels."""
    MINIMAL = "minimal"
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    SEVERE = "severe"


@dataclass
class RevenuePrediction:
    """Revenue prediction result."""
    risk_level: RevenueLossRisk
    risk_probability: float
    estimated_loss_amount: Optional[float]
    loss_percentage: Optional[float]
    denial_probability: float
    underpayment_probability: float
    factors: List[Dict[str, Any]]
    recommendations: List[str]


class RevenuePredictor:
    """
    Revenue loss prediction using XGBoost and Random Forest.
    
    Predicts:
    - Risk of claim denial
    - Risk of underpayment
    - Estimated revenue loss amount
    """
    
    # Feature configuration
    FEATURE_NAMES = [
        'num_icd_codes',
        'num_cpt_codes',
        'total_charge',
        'specialty_code',
        'payer_category',
        'patient_age_group',
        'is_inpatient',
        'has_high_risk_codes',
        'code_complexity_score',
        'historical_denial_rate'
    ]
    
    # Specialty encoding
    SPECIALTIES = [
        'primary_care', 'internal_medicine', 'cardiology',
        'pulmonology', 'nephrology', 'surgery', 'emergency',
        'radiology', 'pathology', 'other'
    ]
    
    # Payer categories
    PAYER_CATEGORIES = [
        'commercial', 'medicare', 'medicaid', 'self_pay', 'other'
    ]
    
    def __init__(self, random_state: int = 42):
        """
        Initialize the revenue predictor.
        
        Args:
            random_state: Random seed for reproducibility
        """
        self.random_state = random_state
        
        # Risk classification model
        self.risk_classifier = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=random_state,
            use_label_encoder=False,
            eval_metric='mlogloss'
        )
        
        # Loss amount regression model
        self.loss_regressor = GradientBoostingRegressor(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=random_state
        )
        
        # Denial probability model
        self.denial_classifier = RandomForestClassifier(
            n_estimators=100,
            max_depth=8,
            random_state=random_state,
            n_jobs=-1
        )
        
        self.scaler = StandardScaler()
        self.specialty_encoder = LabelEncoder()
        self.payer_encoder = LabelEncoder()
        
        # Fit encoders
        self.specialty_encoder.fit(self.SPECIALTIES)
        self.payer_encoder.fit(self.PAYER_CATEGORIES)
        
        self.is_fitted = False
    
    def fit(
        self, 
        features: np.ndarray, 
        risk_labels: np.ndarray,
        loss_amounts: np.ndarray,
        denial_labels: np.ndarray
    ) -> 'RevenuePredictor':
        """
        Fit all prediction models.
        
        Args:
            features: Feature matrix (n_samples, n_features)
            risk_labels: Risk level labels (0-4 for minimal to severe)
            loss_amounts: Actual loss amounts
            denial_labels: Binary denial indicators
            
        Returns:
            self
        """
        # Scale features
        features_scaled = self.scaler.fit_transform(features)
        
        # Fit risk classifier
        self.risk_classifier.fit(features_scaled, risk_labels)
        
        # Fit loss regressor (only on samples with loss > 0)
        loss_mask = loss_amounts > 0
        if np.any(loss_mask):
            self.loss_regressor.fit(
                features_scaled[loss_mask],
                loss_amounts[loss_mask]
            )
        
        # Fit denial classifier
        self.denial_classifier.fit(features_scaled, denial_labels)
        
        self.is_fitted = True
        return self
    
    def fit_synthetic(self, n_samples: int = 2000) -> 'RevenuePredictor':
        """
        Fit with synthetic data for demonstration.
        
        Args:
            n_samples: Number of synthetic samples
            
        Returns:
            self
        """
        np.random.seed(self.random_state)
        
        # Generate synthetic features
        features = np.column_stack([
            np.random.randint(1, 10, n_samples),           # num_icd_codes
            np.random.randint(1, 6, n_samples),            # num_cpt_codes
            np.random.lognormal(6, 1, n_samples),          # total_charge
            np.random.randint(0, len(self.SPECIALTIES), n_samples),  # specialty
            np.random.randint(0, len(self.PAYER_CATEGORIES), n_samples),  # payer
            np.random.randint(0, 5, n_samples),            # age_group
            np.random.binomial(1, 0.3, n_samples),         # is_inpatient
            np.random.binomial(1, 0.2, n_samples),         # has_high_risk_codes
            np.random.uniform(1, 10, n_samples),           # code_complexity
            np.random.uniform(0, 0.3, n_samples),          # historical_denial
        ])
        
        # Generate correlated labels
        base_risk = (
            features[:, 2] / 5000 +  # Higher charges = higher risk
            features[:, 7] * 0.3 +    # High-risk codes
            features[:, 9] * 2        # Historical denial rate
        )
        
        # Risk labels (0-4)
        risk_labels = np.clip(
            (base_risk * 2 + np.random.normal(0, 0.5, n_samples)).astype(int),
            0, 4
        )
        
        # Loss amounts
        loss_amounts = (
            features[:, 2] * 
            (0.1 + risk_labels * 0.1) * 
            (1 + np.random.uniform(-0.2, 0.2, n_samples))
        )
        loss_amounts[risk_labels == 0] = 0  # No loss for minimal risk
        
        # Denial labels
        denial_prob = 0.1 + risk_labels * 0.1 + features[:, 9]
        denial_labels = (np.random.random(n_samples) < denial_prob).astype(int)
        
        return self.fit(features, risk_labels, loss_amounts, denial_labels)
    
    def predict(self, features: np.ndarray) -> List[RevenuePrediction]:
        """
        Predict revenue risk for claims.
        
        Args:
            features: Feature matrix (n_samples, n_features)
            
        Returns:
            List of RevenuePrediction for each sample
        """
        if not self.is_fitted:
            self.fit_synthetic()
        
        # Scale features
        features_scaled = self.scaler.transform(features)
        
        # Get predictions
        risk_proba = self.risk_classifier.predict_proba(features_scaled)
        risk_classes = self.risk_classifier.predict(features_scaled)
        
        loss_estimates = self.loss_regressor.predict(features_scaled)
        
        denial_proba = self.denial_classifier.predict_proba(features_scaled)
        
        # Convert to results
        results = []
        for i in range(len(features)):
            risk_level = self._class_to_risk_level(risk_classes[i])
            
            # Estimate loss percentage
            charge = features[i, 2]  # total_charge is index 2
            loss_pct = loss_estimates[i] / charge if charge > 0 else 0
            loss_pct = np.clip(loss_pct, 0, 1)
            
            # Get contributing factors
            factors = self._analyze_factors(features[i])
            
            # Generate recommendations
            recommendations = self._generate_recommendations(
                risk_level, 
                factors,
                denial_proba[i, 1] if len(denial_proba[i]) > 1 else 0
            )
            
            results.append(RevenuePrediction(
                risk_level=risk_level,
                risk_probability=float(risk_proba[i, risk_classes[i]]),
                estimated_loss_amount=float(loss_estimates[i]) if loss_estimates[i] > 0 else None,
                loss_percentage=float(loss_pct) if loss_pct > 0 else None,
                denial_probability=float(denial_proba[i, 1]) if len(denial_proba[i]) > 1 else 0.1,
                underpayment_probability=float(risk_proba[i, 2:].sum()) if len(risk_proba[i]) > 2 else 0.2,
                factors=factors,
                recommendations=recommendations
            ))
        
        return results
    
    def predict_single(self, features: Dict[str, Any]) -> RevenuePrediction:
        """
        Predict revenue risk for a single claim.
        
        Args:
            features: Dictionary of feature values
            
        Returns:
            RevenuePrediction for the claim
        """
        feature_vector = self._dict_to_vector(features)
        results = self.predict(feature_vector.reshape(1, -1))
        return results[0]
    
    def _dict_to_vector(self, features: Dict[str, Any]) -> np.ndarray:
        """Convert feature dictionary to numpy array."""
        specialty = features.get('specialty', 'other')
        if specialty not in self.SPECIALTIES:
            specialty = 'other'
        
        payer = features.get('payer_category', 'other')
        if payer not in self.PAYER_CATEGORIES:
            payer = 'other'
        
        return np.array([
            features.get('num_icd_codes', 1),
            features.get('num_cpt_codes', 1),
            features.get('total_charge', 200),
            self.specialty_encoder.transform([specialty])[0],
            self.payer_encoder.transform([payer])[0],
            features.get('patient_age_group', 2),
            features.get('is_inpatient', 0),
            features.get('has_high_risk_codes', 0),
            features.get('code_complexity_score', 3),
            features.get('historical_denial_rate', 0.1)
        ])
    
    def _class_to_risk_level(self, risk_class: int) -> RevenueLossRisk:
        """Convert numeric risk class to enum."""
        mapping = {
            0: RevenueLossRisk.MINIMAL,
            1: RevenueLossRisk.LOW,
            2: RevenueLossRisk.MODERATE,
            3: RevenueLossRisk.HIGH,
            4: RevenueLossRisk.SEVERE
        }
        return mapping.get(risk_class, RevenueLossRisk.MODERATE)
    
    def _analyze_factors(self, features: np.ndarray) -> List[Dict[str, Any]]:
        """Analyze factors contributing to revenue risk."""
        factors = []
        
        # High charge amount
        if features[2] > 2000:
            factors.append({
                'factor': 'High charge amount',
                'value': float(features[2]),
                'impact': 'high',
                'description': f'Charge of ${features[2]:.2f} exceeds typical range'
            })
        
        # Many diagnosis codes
        if features[0] > 7:
            factors.append({
                'factor': 'High diagnosis count',
                'value': int(features[0]),
                'impact': 'medium',
                'description': f'{int(features[0])} diagnosis codes may trigger review'
            })
        
        # High-risk codes present
        if features[7] > 0:
            factors.append({
                'factor': 'High-risk codes',
                'value': True,
                'impact': 'high',
                'description': 'Claim contains commonly audited codes'
            })
        
        # Historical denial rate
        if features[9] > 0.2:
            factors.append({
                'factor': 'Historical patterns',
                'value': float(features[9]),
                'impact': 'medium',
                'description': f'Historical denial rate of {features[9]*100:.1f}%'
            })
        
        # Inpatient stay
        if features[6] > 0:
            factors.append({
                'factor': 'Inpatient admission',
                'value': True,
                'impact': 'medium',
                'description': 'Inpatient claims face higher scrutiny'
            })
        
        return factors[:5]
    
    def _generate_recommendations(
        self, 
        risk_level: RevenueLossRisk,
        factors: List[Dict],
        denial_prob: float
    ) -> List[str]:
        """Generate recommendations based on risk analysis."""
        recommendations = []
        
        # Risk-level based recommendations
        if risk_level in [RevenueLossRisk.HIGH, RevenueLossRisk.SEVERE]:
            recommendations.append(
                "Consider pre-billing audit review before submission"
            )
            recommendations.append(
                "Ensure comprehensive documentation supports all charges"
            )
        
        if denial_prob > 0.3:
            recommendations.append(
                "High denial probability - review medical necessity documentation"
            )
        
        # Factor-based recommendations
        for factor in factors:
            if factor['factor'] == 'High charge amount':
                recommendations.append(
                    "Document justification for charges above typical amounts"
                )
            elif factor['factor'] == 'High diagnosis count':
                recommendations.append(
                    "Ensure all diagnoses are supported and medically necessary"
                )
            elif factor['factor'] == 'High-risk codes':
                recommendations.append(
                    "Verify documentation meets requirements for audited codes"
                )
        
        # Remove duplicates while preserving order
        seen = set()
        unique = []
        for rec in recommendations:
            if rec not in seen:
                seen.add(rec)
                unique.append(rec)
        
        return unique[:5]
    
    def get_feature_importance(self) -> Dict[str, float]:
        """Get feature importance from the risk classifier."""
        if not self.is_fitted:
            return {}
        
        importances = self.risk_classifier.feature_importances_
        return dict(zip(self.FEATURE_NAMES, importances))
    
    def save(self, path: str):
        """Save the fitted models."""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
        joblib.dump({
            'risk_classifier': self.risk_classifier,
            'loss_regressor': self.loss_regressor,
            'denial_classifier': self.denial_classifier,
            'scaler': self.scaler,
            'feature_names': self.FEATURE_NAMES
        }, path)
    
    def load(self, path: str) -> 'RevenuePredictor':
        """Load fitted models."""
        data = joblib.load(path)
        self.risk_classifier = data['risk_classifier']
        self.loss_regressor = data['loss_regressor']
        self.denial_classifier = data['denial_classifier']
        self.scaler = data['scaler']
        self.is_fitted = True
        return self


# Create default instance
revenue_predictor = RevenuePredictor()
