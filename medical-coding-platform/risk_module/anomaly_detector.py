"""
Anomaly Detection Module for Medical Claims

Uses Isolation Forest algorithm to detect unusual claim patterns
that may indicate coding errors, fraud, or audit risk.
"""
import numpy as np
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import joblib
import os


@dataclass
class AnomalyResult:
    """Result of anomaly detection."""
    is_anomaly: bool
    anomaly_score: float
    percentile: float
    contributing_factors: List[Dict[str, Any]]
    confidence: float


class ClaimAnomalyDetector:
    """
    Anomaly detection for medical claims using Isolation Forest.
    
    Features analyzed:
    - Number of diagnosis codes
    - Number of procedure codes
    - Claim amount
    - Provider patterns
    - Code combinations
    """
    
    # Feature names for interpretability
    FEATURE_NAMES = [
        'num_icd_codes',
        'num_cpt_codes',
        'claim_amount',
        'claim_vs_specialty_avg',
        'unique_code_categories',
        'high_risk_code_count',
        'chronic_condition_count',
        'length_of_stay'
    ]
    
    def __init__(
        self,
        contamination: float = 0.1,
        n_estimators: int = 100,
        random_state: int = 42
    ):
        """
        Initialize the anomaly detector.
        
        Args:
            contamination: Expected proportion of anomalies
            n_estimators: Number of trees in the forest
            random_state: Random seed for reproducibility
        """
        self.contamination = contamination
        self.n_estimators = n_estimators
        self.random_state = random_state
        
        self.model = IsolationForest(
            contamination=contamination,
            n_estimators=n_estimators,
            max_samples='auto',
            random_state=random_state,
            n_jobs=-1
        )
        
        self.scaler = StandardScaler()
        self.is_fitted = False
        
        # Thresholds for interpretability
        self.feature_thresholds = {
            'num_icd_codes': (1, 10),
            'num_cpt_codes': (1, 8),
            'claim_amount': (50, 5000),
            'claim_vs_specialty_avg': (0.5, 2.0),
            'unique_code_categories': (1, 5),
            'high_risk_code_count': (0, 2),
            'chronic_condition_count': (0, 4),
            'length_of_stay': (0, 7)
        }
    
    def fit(self, claim_features: np.ndarray) -> 'ClaimAnomalyDetector':
        """
        Fit the anomaly detector on historical claim data.
        
        Args:
            claim_features: Feature matrix (n_samples, n_features)
            
        Returns:
            self
        """
        # Scale features
        features_scaled = self.scaler.fit_transform(claim_features)
        
        # Fit isolation forest
        self.model.fit(features_scaled)
        
        self.is_fitted = True
        return self
    
    def fit_synthetic(self, n_samples: int = 1000) -> 'ClaimAnomalyDetector':
        """
        Fit with synthetic data for demonstration.
        
        Args:
            n_samples: Number of synthetic samples
            
        Returns:
            self
        """
        np.random.seed(self.random_state)
        
        # Generate normal claim patterns
        synthetic_data = np.column_stack([
            np.random.randint(1, 8, n_samples),          # num_icd_codes
            np.random.randint(1, 5, n_samples),          # num_cpt_codes
            np.random.lognormal(5.5, 0.8, n_samples),    # claim_amount
            np.random.uniform(0.7, 1.3, n_samples),      # claim_vs_specialty_avg
            np.random.randint(1, 4, n_samples),          # unique_code_categories
            np.random.poisson(0.5, n_samples),           # high_risk_code_count
            np.random.randint(0, 4, n_samples),          # chronic_condition_count
            np.random.poisson(2, n_samples),             # length_of_stay
        ])
        
        return self.fit(synthetic_data)
    
    def detect(self, claim_features: np.ndarray) -> List[AnomalyResult]:
        """
        Detect anomalies in claims.
        
        Args:
            claim_features: Feature matrix (n_samples, n_features)
            
        Returns:
            List of AnomalyResult for each sample
        """
        if not self.is_fitted:
            self.fit_synthetic()
        
        # Scale features
        features_scaled = self.scaler.transform(claim_features)
        
        # Get predictions and scores
        predictions = self.model.predict(features_scaled)
        scores = self.model.decision_function(features_scaled)
        
        # Convert to results
        results = []
        for i, (pred, score) in enumerate(zip(predictions, scores)):
            is_anomaly = pred == -1
            
            # Normalize score to 0-1 (lower score = more anomalous)
            normalized_score = (score + 0.5) / 1.0
            normalized_score = np.clip(normalized_score, 0, 1)
            
            # Calculate percentile
            percentile = self._calculate_percentile(score)
            
            # Identify contributing factors
            factors = self._identify_factors(claim_features[i])
            
            # Calculate confidence
            confidence = self._calculate_confidence(score, factors)
            
            results.append(AnomalyResult(
                is_anomaly=is_anomaly,
                anomaly_score=1 - normalized_score,  # Invert so higher = more anomalous
                percentile=percentile,
                contributing_factors=factors,
                confidence=confidence
            ))
        
        return results
    
    def detect_single(self, features: Dict[str, float]) -> AnomalyResult:
        """
        Detect anomaly for a single claim.
        
        Args:
            features: Dictionary of feature values
            
        Returns:
            AnomalyResult for the claim
        """
        feature_vector = self._dict_to_vector(features)
        results = self.detect(feature_vector.reshape(1, -1))
        return results[0]
    
    def _dict_to_vector(self, features: Dict[str, float]) -> np.ndarray:
        """Convert feature dictionary to numpy array."""
        return np.array([
            features.get('num_icd_codes', 1),
            features.get('num_cpt_codes', 1),
            features.get('claim_amount', 200),
            features.get('claim_vs_specialty_avg', 1.0),
            features.get('unique_code_categories', 1),
            features.get('high_risk_code_count', 0),
            features.get('chronic_condition_count', 0),
            features.get('length_of_stay', 0)
        ])
    
    def _calculate_percentile(self, score: float) -> float:
        """Calculate percentile ranking of anomaly score."""
        # Approximate percentile based on score
        # Scores typically range from -0.5 to 0.5
        percentile = 50 + (score * 100)
        return float(np.clip(percentile, 0, 100))
    
    def _identify_factors(self, features: np.ndarray) -> List[Dict[str, Any]]:
        """Identify factors contributing to anomaly."""
        factors = []
        
        for i, (name, value) in enumerate(zip(self.FEATURE_NAMES, features)):
            min_thresh, max_thresh = self.feature_thresholds.get(name, (0, 100))
            
            if value < min_thresh:
                factors.append({
                    'feature': name,
                    'value': float(value),
                    'direction': 'low',
                    'threshold': min_thresh,
                    'impact': abs(min_thresh - value) / max(min_thresh, 1)
                })
            elif value > max_thresh:
                factors.append({
                    'feature': name,
                    'value': float(value),
                    'direction': 'high',
                    'threshold': max_thresh,
                    'impact': abs(value - max_thresh) / max(max_thresh, 1)
                })
        
        # Sort by impact
        factors.sort(key=lambda x: x['impact'], reverse=True)
        
        return factors[:5]
    
    def _calculate_confidence(
        self, 
        score: float, 
        factors: List[Dict]
    ) -> float:
        """Calculate confidence in the anomaly detection."""
        # Base confidence from score magnitude
        base_confidence = abs(score) / 0.5  # Normalize to ~0-1
        base_confidence = np.clip(base_confidence, 0.3, 0.95)
        
        # Adjust based on number of contributing factors
        factor_adjustment = len(factors) * 0.05
        
        return float(np.clip(base_confidence + factor_adjustment, 0.5, 0.95))
    
    def save(self, path: str):
        """Save the fitted model."""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
        joblib.dump({
            'model': self.model,
            'scaler': self.scaler,
            'config': {
                'contamination': self.contamination,
                'n_estimators': self.n_estimators,
                'feature_names': self.FEATURE_NAMES
            }
        }, path)
    
    def load(self, path: str) -> 'ClaimAnomalyDetector':
        """Load a fitted model."""
        data = joblib.load(path)
        self.model = data['model']
        self.scaler = data['scaler']
        self.is_fitted = True
        return self


class MultiVariateAnomalyDetector:
    """
    Multi-variate anomaly detector that combines multiple detection methods.
    """
    
    def __init__(self):
        """Initialize the multi-variate detector."""
        self.detectors = {
            'isolation_forest': ClaimAnomalyDetector(contamination=0.1),
            'isolation_forest_strict': ClaimAnomalyDetector(contamination=0.05),
        }
        self.weights = {
            'isolation_forest': 0.6,
            'isolation_forest_strict': 0.4,
        }
    
    def fit(self, claim_features: np.ndarray) -> 'MultiVariateAnomalyDetector':
        """Fit all detectors."""
        for detector in self.detectors.values():
            detector.fit(claim_features)
        return self
    
    def detect(self, claim_features: np.ndarray) -> List[AnomalyResult]:
        """
        Detect anomalies using ensemble of methods.
        
        Args:
            claim_features: Feature matrix
            
        Returns:
            List of combined AnomalyResults
        """
        # Get results from each detector
        all_results = {}
        for name, detector in self.detectors.items():
            all_results[name] = detector.detect(claim_features)
        
        # Combine results
        combined = []
        for i in range(len(claim_features)):
            weighted_score = 0
            is_anomaly_votes = 0
            all_factors = []
            
            for name, results in all_results.items():
                result = results[i]
                weighted_score += result.anomaly_score * self.weights[name]
                is_anomaly_votes += int(result.is_anomaly) * self.weights[name]
                all_factors.extend(result.contributing_factors)
            
            # Deduplicate factors
            unique_factors = {}
            for f in all_factors:
                key = f['feature']
                if key not in unique_factors or f['impact'] > unique_factors[key]['impact']:
                    unique_factors[key] = f
            
            combined.append(AnomalyResult(
                is_anomaly=is_anomaly_votes > 0.5,
                anomaly_score=weighted_score,
                percentile=50 + (1 - weighted_score) * 50,
                contributing_factors=list(unique_factors.values())[:5],
                confidence=min(0.95, weighted_score + 0.5)
            ))
        
        return combined


# Create default instance
anomaly_detector = ClaimAnomalyDetector()
