"""
Unified Validation Engine

Combines ICD-10, CPT, and cross-code validation into a single interface.
"""
from typing import List, Dict, Optional, Any
from dataclasses import dataclass, field
from enum import Enum

from rule_engine.icd10_rules import icd10_rules, ValidationResult, ValidationSeverity
from rule_engine.cpt_rules import cpt_rules, CPTValidationResult


class ValidationLevel(Enum):
    """Overall validation level."""
    PASS = "pass"
    WARNING = "warning"
    FAIL = "fail"


@dataclass
class ComprehensiveValidationResult:
    """Comprehensive validation result combining all checks."""
    overall_status: ValidationLevel
    icd_results: List[ValidationResult] = field(default_factory=list)
    cpt_results: List[CPTValidationResult] = field(default_factory=list)
    cross_validation_results: List[Dict[str, Any]] = field(default_factory=list)
    summary: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            'overall_status': self.overall_status.value,
            'icd_issues': [
                {
                    'code': r.code,
                    'rule': r.rule_name,
                    'severity': r.severity.value,
                    'message': r.message,
                    'suggestion': r.suggestion
                }
                for r in self.icd_results if not r.is_valid
            ],
            'cpt_issues': [
                {
                    'code': r.code,
                    'rule': r.rule_name,
                    'message': r.message,
                    'suggestion': r.suggestion
                }
                for r in self.cpt_results if not r.is_valid
            ],
            'cross_validation_issues': self.cross_validation_results,
            'summary': self.summary
        }


class ValidationEngine:
    """
    Unified validation engine for medical codes.
    
    Combines:
    - ICD-10 validation rules
    - CPT validation rules
    - Cross-code validation (ICD-CPT compatibility)
    - Medical necessity checks
    """
    
    # ICD-CPT compatibility rules
    INCOMPATIBLE_PAIRS: Dict[str, set] = {
        # Routine preventive visit cannot be used with acute diagnoses
        '99381': {'J18.9', 'A41.9', 'I21.9'},  # New patient preventive
        '99391': {'J18.9', 'A41.9', 'I21.9'},  # Established preventive
        # Delivery codes require pregnancy diagnosis
        '59400': {'Z33.1', 'O80', 'O82'},  # Need pregnancy/delivery dx
    }
    
    # Medical necessity requirements
    MEDICAL_NECESSITY: Dict[str, set] = {
        # Cardiac procedures require cardiac diagnoses
        '93000': {'I', 'R00', 'R01'},  # ECG - cardiac codes
        '93306': {'I', 'Q2'},  # Echo - cardiac codes
        # Pulmonary procedures
        '94010': {'J', 'R06'},  # Spirometry - respiratory codes
    }
    
    def __init__(self):
        """Initialize the validation engine."""
        self.icd10_validator = icd10_rules
        self.cpt_validator = cpt_rules
    
    def validate(
        self,
        icd_codes: List[str],
        cpt_codes: Optional[List[str]] = None,
        patient_gender: Optional[str] = None,
        patient_age: Optional[int] = None
    ) -> ComprehensiveValidationResult:
        """
        Perform comprehensive validation on all codes.
        
        Args:
            icd_codes: List of ICD-10 diagnosis codes
            cpt_codes: Optional list of CPT procedure codes
            patient_gender: Optional patient gender
            patient_age: Optional patient age
            
        Returns:
            ComprehensiveValidationResult with all validation findings
        """
        # Validate ICD codes
        icd_results = self.icd10_validator.validate_all(
            codes=icd_codes,
            gender=patient_gender,
            age=patient_age
        )
        
        # Validate CPT codes
        cpt_results = []
        if cpt_codes:
            cpt_results = self.cpt_validator.validate_all(
                codes=cpt_codes,
                num_diagnoses=len(icd_codes)
            )
        
        # Cross-validation
        cross_results = []
        if cpt_codes:
            cross_results.extend(
                self._check_icd_cpt_compatibility(icd_codes, cpt_codes)
            )
            cross_results.extend(
                self._check_medical_necessity(icd_codes, cpt_codes)
            )
        
        # Determine overall status
        icd_errors = sum(1 for r in icd_results if r.severity == ValidationSeverity.ERROR)
        icd_warnings = sum(1 for r in icd_results if r.severity == ValidationSeverity.WARNING)
        cpt_errors = sum(1 for r in cpt_results if not r.is_valid)
        cross_errors = len([r for r in cross_results if r.get('severity') == 'error'])
        
        total_errors = icd_errors + cpt_errors + cross_errors
        total_warnings = icd_warnings + len([r for r in cross_results if r.get('severity') == 'warning'])
        
        if total_errors > 0:
            overall_status = ValidationLevel.FAIL
        elif total_warnings > 0:
            overall_status = ValidationLevel.WARNING
        else:
            overall_status = ValidationLevel.PASS
        
        # Generate summary
        summary = {
            'icd_codes_checked': len(icd_codes),
            'cpt_codes_checked': len(cpt_codes) if cpt_codes else 0,
            'total_errors': total_errors,
            'total_warnings': total_warnings,
            'icd_errors': icd_errors,
            'icd_warnings': icd_warnings,
            'cpt_errors': cpt_errors,
            'cross_validation_issues': len(cross_results)
        }
        
        return ComprehensiveValidationResult(
            overall_status=overall_status,
            icd_results=icd_results,
            cpt_results=cpt_results,
            cross_validation_results=cross_results,
            summary=summary
        )
    
    def _check_icd_cpt_compatibility(
        self,
        icd_codes: List[str],
        cpt_codes: List[str]
    ) -> List[Dict[str, Any]]:
        """Check ICD-CPT code compatibility."""
        issues = []
        icd_set = set(icd_codes)
        
        for cpt in cpt_codes:
            base_cpt = cpt[:5]
            
            if base_cpt in self.INCOMPATIBLE_PAIRS:
                incompatible = self.INCOMPATIBLE_PAIRS[base_cpt]
                conflicts = icd_set & incompatible
                
                if conflicts:
                    issues.append({
                        'type': 'incompatible_pair',
                        'cpt_code': cpt,
                        'icd_codes': list(conflicts),
                        'severity': 'error',
                        'message': f"CPT {cpt} is incompatible with ICD codes: {conflicts}",
                        'suggestion': "Review code pairing for appropriateness"
                    })
        
        return issues
    
    def _check_medical_necessity(
        self,
        icd_codes: List[str],
        cpt_codes: List[str]
    ) -> List[Dict[str, Any]]:
        """Check medical necessity - procedures should have supporting diagnoses."""
        issues = []
        
        for cpt in cpt_codes:
            base_cpt = cpt[:5]
            
            if base_cpt in self.MEDICAL_NECESSITY:
                required_prefixes = self.MEDICAL_NECESSITY[base_cpt]
                
                # Check if any ICD code starts with required prefixes
                has_support = any(
                    any(icd.startswith(prefix) for prefix in required_prefixes)
                    for icd in icd_codes
                )
                
                if not has_support:
                    issues.append({
                        'type': 'medical_necessity',
                        'cpt_code': cpt,
                        'severity': 'warning',
                        'message': f"CPT {cpt} may lack supporting diagnosis",
                        'suggestion': f"Ensure diagnosis codes support medical necessity for this procedure"
                    })
        
        return issues
    
    def quick_validate_icd(self, code: str) -> Dict[str, Any]:
        """
        Quick validation for a single ICD code.
        
        Args:
            code: ICD-10 code to validate
            
        Returns:
            Dictionary with validation result
        """
        result = self.icd10_validator.validate_format(code)
        return {
            'code': code,
            'is_valid': result.is_valid,
            'message': result.message,
            'suggestion': result.suggestion
        }
    
    def quick_validate_cpt(self, code: str) -> Dict[str, Any]:
        """
        Quick validation for a single CPT code.
        
        Args:
            code: CPT code to validate
            
        Returns:
            Dictionary with validation result
        """
        result = self.cpt_validator.validate_format(code)
        return {
            'code': code,
            'is_valid': result.is_valid,
            'message': result.message,
            'suggestion': result.suggestion
        }
    
    def get_code_info(self, code: str) -> Dict[str, Any]:
        """
        Get information about a code.
        
        Args:
            code: ICD-10 or CPT code
            
        Returns:
            Dictionary with code information
        """
        code = code.strip().upper()
        
        # Check if it's an ICD-10 code
        if code and code[0].isalpha():
            return {
                'code': code,
                'type': 'ICD-10',
                'format_valid': self.icd10_validator.validate_format(code).is_valid,
                'is_gender_specific': (
                    code[:3] in self.icd10_validator.male_prefixes or
                    code[:3] in self.icd10_validator.female_prefixes
                ),
                'is_pediatric': code[:3] in self.icd10_validator.newborn_prefixes
            }
        
        # Assume it's a CPT code
        return {
            'code': code,
            'type': 'CPT',
            'format_valid': self.cpt_validator.validate_format(code).is_valid,
            'category': self.cpt_validator.get_category(code).value if self.cpt_validator.get_category(code) else None,
            'is_high_risk': code[:5] in self.cpt_validator.HIGH_RISK_CODES
        }


# Singleton instance
validation_engine = ValidationEngine()
