"""
CPT Code Validation Rules Module

This module contains rules and validation logic for CPT procedure codes.
"""
import re
from typing import Dict, List, Set, Optional
from dataclasses import dataclass
from enum import Enum


class CPTCategory(Enum):
    """CPT code categories."""
    EVALUATION_MANAGEMENT = "E&M"
    ANESTHESIA = "Anesthesia"
    SURGERY = "Surgery"
    RADIOLOGY = "Radiology"
    PATHOLOGY = "Pathology"
    MEDICINE = "Medicine"
    CATEGORY_II = "Category II"
    CATEGORY_III = "Category III"


@dataclass
class CPTValidationResult:
    """Result of a CPT validation check."""
    is_valid: bool
    code: str
    rule_name: str
    message: str
    suggestion: Optional[str] = None


class CPTRules:
    """
    CPT code validation rules.
    
    Provides validation for CPT procedure codes including:
    - Format validation
    - Category identification
    - Modifier validation
    - E&M level requirements
    - Bundling rules
    """
    
    # CPT format patterns
    CPT_PATTERN = re.compile(r'^\d{5}$')
    CPT_WITH_MODIFIER = re.compile(r'^\d{5}-\d{2}$')
    CATEGORY_II_PATTERN = re.compile(r'^\d{4}F$')
    CATEGORY_III_PATTERN = re.compile(r'^\d{4}T$')
    
    # Code ranges by category
    CODE_RANGES = {
        CPTCategory.EVALUATION_MANAGEMENT: (99201, 99499),
        CPTCategory.ANESTHESIA: (00100, 01999),
        CPTCategory.SURGERY: (10021, 69990),
        CPTCategory.RADIOLOGY: (70010, 79999),
        CPTCategory.PATHOLOGY: (80047, 89398),
        CPTCategory.MEDICINE: (90281, 99199),
    }
    
    # Valid modifiers
    VALID_MODIFIERS: Set[str] = {
        '22', '23', '24', '25', '26', '27',
        '32', '33',
        '47',
        '50', '51', '52', '53', '54', '55', '56', '57', '58', '59',
        '62', '63', '66',
        '73', '74', '76', '77', '78', '79',
        '80', '81', '82',
        '90', '91', '92', '95', '96', '97', '99',
        'LT', 'RT', 'TC', 'XE', 'XP', 'XS', 'XU',
    }
    
    # E&M complexity requirements
    EM_REQUIREMENTS: Dict[str, Dict] = {
        # Office/Outpatient E&M (New patients)
        '99202': {
            'complexity': 'straightforward',
            'time_range': (15, 29),
            'min_elements': 1
        },
        '99203': {
            'complexity': 'low',
            'time_range': (30, 44),
            'min_elements': 2
        },
        '99204': {
            'complexity': 'moderate',
            'time_range': (45, 59),
            'min_elements': 3
        },
        '99205': {
            'complexity': 'high',
            'time_range': (60, 74),
            'min_elements': 4
        },
        # Office/Outpatient E&M (Established patients)
        '99211': {
            'complexity': 'minimal',
            'time_range': (0, 0),
            'min_elements': 0
        },
        '99212': {
            'complexity': 'straightforward',
            'time_range': (10, 19),
            'min_elements': 1
        },
        '99213': {
            'complexity': 'low',
            'time_range': (20, 29),
            'min_elements': 2
        },
        '99214': {
            'complexity': 'moderate',
            'time_range': (30, 39),
            'min_elements': 3
        },
        '99215': {
            'complexity': 'high',
            'time_range': (40, 54),
            'min_elements': 4
        },
        # Hospital inpatient E&M
        '99221': {
            'complexity': 'low',
            'time_range': (40, 54),
            'min_elements': 2
        },
        '99222': {
            'complexity': 'moderate',
            'time_range': (55, 69),
            'min_elements': 3
        },
        '99223': {
            'complexity': 'high',
            'time_range': (70, 84),
            'min_elements': 4
        },
    }
    
    # Bundled codes (code pairs that should not be billed together)
    BUNDLED_CODES: Dict[str, Set[str]] = {
        '99213': {'99211', '99212'},  # Can't bill lower E&M with higher
        '99214': {'99211', '99212', '99213'},
        '99215': {'99211', '99212', '99213', '99214'},
        '93000': {'93005', '93010'},  # ECG global includes components
    }
    
    # Codes that require documentation support
    HIGH_RISK_CODES: Set[str] = {
        '99215', '99205',  # High complexity E&M
        '99223',  # High complexity inpatient
        '99291', '99292',  # Critical care
    }
    
    def __init__(self):
        """Initialize CPT rules validator."""
        pass
    
    def validate_format(self, code: str) -> CPTValidationResult:
        """
        Validate CPT code format.
        
        Args:
            code: The CPT code to validate
            
        Returns:
            CPTValidationResult with format validation outcome
        """
        code = code.strip().upper()
        
        if not code:
            return CPTValidationResult(
                is_valid=False,
                code=code,
                rule_name="format_validation",
                message="Empty code provided",
                suggestion="Provide a valid CPT code"
            )
        
        # Check standard 5-digit format
        if self.CPT_PATTERN.match(code):
            return CPTValidationResult(
                is_valid=True,
                code=code,
                rule_name="format_validation",
                message="Valid CPT format"
            )
        
        # Check code with modifier
        if self.CPT_WITH_MODIFIER.match(code):
            base_code = code[:5]
            modifier = code[6:]
            
            if modifier not in self.VALID_MODIFIERS:
                return CPTValidationResult(
                    is_valid=False,
                    code=code,
                    rule_name="modifier_validation",
                    message=f"Invalid modifier: {modifier}",
                    suggestion=f"Valid modifiers include: 25, 26, 59, etc."
                )
            
            return CPTValidationResult(
                is_valid=True,
                code=code,
                rule_name="format_validation",
                message="Valid CPT format with modifier"
            )
        
        # Check Category II (performance measures)
        if self.CATEGORY_II_PATTERN.match(code):
            return CPTValidationResult(
                is_valid=True,
                code=code,
                rule_name="format_validation",
                message="Valid Category II CPT code"
            )
        
        # Check Category III (emerging technology)
        if self.CATEGORY_III_PATTERN.match(code):
            return CPTValidationResult(
                is_valid=True,
                code=code,
                rule_name="format_validation",
                message="Valid Category III CPT code"
            )
        
        return CPTValidationResult(
            is_valid=False,
            code=code,
            rule_name="format_validation",
            message=f"Invalid CPT format: {code}",
            suggestion="CPT codes should be 5 digits, optionally with -XX modifier"
        )
    
    def get_category(self, code: str) -> Optional[CPTCategory]:
        """
        Get the category for a CPT code.
        
        Args:
            code: CPT code (without modifier)
            
        Returns:
            CPTCategory or None if not found
        """
        base_code = code[:5] if len(code) >= 5 else code
        
        try:
            code_num = int(base_code)
        except ValueError:
            return None
        
        for category, (start, end) in self.CODE_RANGES.items():
            if start <= code_num <= end:
                return category
        
        return None
    
    def validate_em_level(
        self, 
        code: str, 
        num_diagnoses: int,
        complexity_claimed: Optional[str] = None
    ) -> CPTValidationResult:
        """
        Validate E&M level against documentation requirements.
        
        Args:
            code: E&M CPT code
            num_diagnoses: Number of diagnoses supporting the visit
            complexity_claimed: Claimed complexity level
            
        Returns:
            CPTValidationResult with E&M validation outcome
        """
        base_code = code[:5]
        
        if base_code not in self.EM_REQUIREMENTS:
            return CPTValidationResult(
                is_valid=True,
                code=code,
                rule_name="em_level_validation",
                message="Not an E&M code requiring level validation"
            )
        
        requirements = self.EM_REQUIREMENTS[base_code]
        min_elements = requirements['min_elements']
        
        if num_diagnoses < min_elements:
            return CPTValidationResult(
                is_valid=False,
                code=code,
                rule_name="em_level_validation",
                message=f"E&M level {base_code} requires at least {min_elements} diagnosis elements, found {num_diagnoses}",
                suggestion=f"Consider lower E&M level or add supporting diagnoses"
            )
        
        if base_code in self.HIGH_RISK_CODES:
            return CPTValidationResult(
                is_valid=True,
                code=code,
                rule_name="em_level_validation",
                message=f"High-complexity E&M code - ensure documentation supports medical necessity"
            )
        
        return CPTValidationResult(
            is_valid=True,
            code=code,
            rule_name="em_level_validation",
            message="E&M level appears appropriate"
        )
    
    def check_bundling(self, codes: List[str]) -> List[CPTValidationResult]:
        """
        Check for bundled code violations.
        
        Args:
            codes: List of CPT codes
            
        Returns:
            List of CPTValidationResults for bundling issues
        """
        results = []
        code_set = {c[:5] for c in codes}  # Base codes only
        
        for primary, bundled in self.BUNDLED_CODES.items():
            if primary in code_set:
                conflicts = code_set & bundled
                if conflicts:
                    results.append(CPTValidationResult(
                        is_valid=False,
                        code=primary,
                        rule_name="bundling_validation",
                        message=f"Code {primary} bundles with {conflicts}",
                        suggestion="Remove bundled codes or apply appropriate modifier"
                    ))
        
        return results
    
    def validate_modifier_usage(
        self, 
        code: str, 
        procedure_context: Optional[str] = None
    ) -> CPTValidationResult:
        """
        Validate modifier usage on a code.
        
        Args:
            code: CPT code with modifier
            procedure_context: Optional context about the procedure
            
        Returns:
            CPTValidationResult with modifier validation
        """
        if '-' not in code:
            return CPTValidationResult(
                is_valid=True,
                code=code,
                rule_name="modifier_validation",
                message="No modifier present"
            )
        
        base_code = code[:5]
        modifier = code[6:]
        
        # Modifier 25 (Significant, separately identifiable E&M)
        if modifier == '25':
            category = self.get_category(base_code)
            if category != CPTCategory.EVALUATION_MANAGEMENT:
                return CPTValidationResult(
                    is_valid=False,
                    code=code,
                    rule_name="modifier_validation",
                    message="Modifier 25 is only valid for E&M codes",
                    suggestion="Remove modifier 25 from non-E&M code"
                )
        
        # Modifier 26 (Professional component)
        if modifier == '26':
            category = self.get_category(base_code)
            if category not in [CPTCategory.RADIOLOGY, CPTCategory.PATHOLOGY]:
                return CPTValidationResult(
                    is_valid=False,
                    code=code,
                    rule_name="modifier_validation",
                    message="Modifier 26 is typically used with radiology/pathology codes",
                    suggestion="Verify modifier 26 is appropriate for this code"
                )
        
        return CPTValidationResult(
            is_valid=True,
            code=code,
            rule_name="modifier_validation",
            message="Modifier usage appears valid"
        )
    
    def validate_all(
        self, 
        codes: List[str],
        num_diagnoses: int = 0
    ) -> List[CPTValidationResult]:
        """
        Run all validation checks on CPT codes.
        
        Args:
            codes: List of CPT codes
            num_diagnoses: Number of supporting diagnoses
            
        Returns:
            List of all CPTValidationResults
        """
        results = []
        
        for code in codes:
            # Format validation
            format_result = self.validate_format(code)
            if not format_result.is_valid:
                results.append(format_result)
                continue
            
            # E&M level validation
            em_result = self.validate_em_level(code, num_diagnoses)
            if not em_result.is_valid:
                results.append(em_result)
            
            # Modifier validation
            modifier_result = self.validate_modifier_usage(code)
            if not modifier_result.is_valid:
                results.append(modifier_result)
        
        # Check bundling
        results.extend(self.check_bundling(codes))
        
        return results


# Singleton instance
cpt_rules = CPTRules()
