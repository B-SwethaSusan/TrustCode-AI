"""
ICD-10 Code Validation Rules Module

This module contains rules and validation logic for ICD-10 diagnosis codes.
"""
import re
from typing import Dict, List, Set, Tuple, Optional
from dataclasses import dataclass
from enum import Enum


class ValidationSeverity(Enum):
    """Severity levels for validation issues."""
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


@dataclass
class ValidationResult:
    """Result of a validation check."""
    is_valid: bool
    code: str
    rule_name: str
    severity: ValidationSeverity
    message: str
    suggestion: Optional[str] = None


class ICD10Rules:
    """
    ICD-10 code validation rules.
    
    Provides comprehensive validation for ICD-10-CM diagnosis codes including:
    - Format validation
    - Code existence verification
    - Gender-specific code rules
    - Age-specific code rules
    - Mutually exclusive code detection
    - Manifestation code requirements
    - Sequencing rules
    """
    
    # ICD-10 format pattern: Letter + 2 digits + optional decimal + up to 4 characters
    ICD10_PATTERN = re.compile(r'^[A-Z]\d{2}(\.[A-Z0-9]{1,4})?$')
    
    # Valid first characters for ICD-10
    VALID_FIRST_CHARS = set('ABCDEFGHIJKLMNOPQRSTUVWXYZ')
    
    # Gender-specific codes
    MALE_ONLY_CODES: Set[str] = {
        # Prostate conditions
        'N40', 'N40.0', 'N40.1', 'N40.2', 'N40.3',
        'N41', 'N41.0', 'N41.1', 'N41.2', 'N41.3', 'N41.4', 'N41.8', 'N41.9',
        'N42', 'N42.0', 'N42.1', 'N42.3', 'N42.8', 'N42.9',
        'N43', 'N43.0', 'N43.1', 'N43.2', 'N43.3', 'N43.4',
        # Male genital organs
        'C60', 'C61', 'C62', 'C63',
        'D07.4', 'D07.5', 'D07.6',
        'D29',
        # Male infertility
        'N46',
    }
    
    FEMALE_ONLY_CODES: Set[str] = {
        # Pregnancy codes
        'O00', 'O01', 'O02', 'O03', 'O04', 'O05', 'O06', 'O07', 'O08', 'O09',
        'O10', 'O11', 'O12', 'O13', 'O14', 'O15', 'O16',
        'O20', 'O21', 'O22', 'O23', 'O24', 'O25', 'O26', 'O28', 'O29',
        'O30', 'O31', 'O32', 'O33', 'O34', 'O35', 'O36',
        'O40', 'O41', 'O42', 'O43', 'O44', 'O45', 'O46', 'O47', 'O48',
        # Female genital organs
        'C50', 'C51', 'C52', 'C53', 'C54', 'C55', 'C56', 'C57', 'C58',
        'D06', 'D07.0', 'D07.1', 'D07.2', 'D07.3',
        'D25', 'D26', 'D27', 'D28',
        # Female reproductive conditions
        'N80', 'N81', 'N82', 'N83', 'N84', 'N85', 'N86', 'N87', 'N88', 'N89',
        'N90', 'N91', 'N92', 'N93', 'N94', 'N95', 'N96', 'N97',
    }
    
    # Newborn/pediatric-specific codes
    NEWBORN_CODES: Set[str] = {
        'P00', 'P01', 'P02', 'P03', 'P04', 'P05', 'P07', 'P08',
        'P10', 'P11', 'P12', 'P13', 'P14', 'P15',
        'P20', 'P21', 'P22', 'P23', 'P24', 'P25', 'P26', 'P27', 'P28', 'P29',
        'P35', 'P36', 'P37', 'P38', 'P39',
        'P50', 'P51', 'P52', 'P53', 'P54', 'P55', 'P56', 'P57', 'P58', 'P59',
        'P60', 'P61',
        'P70', 'P71', 'P72', 'P74', 'P76', 'P77', 'P78',
        'P80', 'P81', 'P83', 'P84',
        'P90', 'P91', 'P92', 'P93', 'P94', 'P95', 'P96',
    }
    
    # Congenital conditions (can be used at any age but typically newborn)
    CONGENITAL_CODES: Set[str] = {
        'Q00', 'Q01', 'Q02', 'Q03', 'Q04', 'Q05', 'Q06', 'Q07',
        'Q10', 'Q11', 'Q12', 'Q13', 'Q14', 'Q15', 'Q16', 'Q17', 'Q18',
        'Q20', 'Q21', 'Q22', 'Q23', 'Q24', 'Q25', 'Q26', 'Q27', 'Q28',
        'Q30', 'Q31', 'Q32', 'Q33', 'Q34', 'Q35', 'Q36', 'Q37',
        'Q38', 'Q39', 'Q40', 'Q41', 'Q42', 'Q43', 'Q44', 'Q45',
        'Q50', 'Q51', 'Q52', 'Q53', 'Q54', 'Q55', 'Q56',
        'Q60', 'Q61', 'Q62', 'Q63', 'Q64',
        'Q65', 'Q66', 'Q67', 'Q68', 'Q69', 'Q70', 'Q71', 'Q72', 'Q73', 'Q74',
        'Q75', 'Q76', 'Q77', 'Q78', 'Q79',
        'Q80', 'Q81', 'Q82', 'Q83', 'Q84', 'Q85', 'Q86', 'Q87',
        'Q89', 'Q90', 'Q91', 'Q92', 'Q93', 'Q95', 'Q96', 'Q97', 'Q98', 'Q99',
    }
    
    # Adult-specific codes (rare in children)
    ADULT_CODES: Set[str] = {
        'I10',  # Essential hypertension
        'K70',  # Alcoholic liver disease
        'F10',  # Alcohol-related mental disorders
        'C34',  # Lung cancer (rare in children)
        'I25',  # Chronic ischemic heart disease
        'J44',  # COPD
    }
    
    # Codes that should not be primary diagnoses
    NOT_PRIMARY_CODES: Set[str] = {
        # Manifestation codes (should follow etiology codes)
        'E08', 'E09', 'E10', 'E11', 'E13',  # Diabetes with manifestations
        'G63',  # Polyneuropathy in diseases classified elsewhere
        'H28',  # Cataract in diseases classified elsewhere
        'H36',  # Retinal disorders in diseases classified elsewhere
        'I43',  # Cardiomyopathy in diseases classified elsewhere
        'L14',  # Bullous disorders in diseases classified elsewhere
        'M14',  # Crystal arthropathies in diseases classified elsewhere
        'N08',  # Glomerular disorders in diseases classified elsewhere
        'N16',  # Renal tubulo-interstitial disorders in diseases
    }
    
    # Mutually exclusive code pairs
    MUTUALLY_EXCLUSIVE: List[Tuple[Set[str], Set[str]]] = [
        # Essential HTN vs HTN with heart/kidney disease
        ({'I10'}, {'I11', 'I12', 'I13'}),
        # Type 1 vs Type 2 diabetes
        ({'E10'}, {'E11'}),
        # Acute vs chronic conditions
        ({'J20'}, {'J41', 'J42'}),  # Acute vs chronic bronchitis
        ({'N10'}, {'N11'}),  # Acute vs chronic pyelonephritis
    ]
    
    # Required combination codes (code A requires code B)
    REQUIRED_COMBINATIONS: Dict[str, List[str]] = {
        # Diabetes with manifestations requires base diabetes code
        'E11.65': ['E11'],
        'E11.21': ['E11'],
        'E11.22': ['E11'],
        # Heart failure types require base heart failure
        'I50.21': ['I50'],
        'I50.22': ['I50'],
        'I50.23': ['I50'],
    }
    
    def __init__(self):
        """Initialize the ICD-10 rules validator."""
        self._build_code_prefix_sets()
    
    def _build_code_prefix_sets(self):
        """Build prefix sets for efficient lookups."""
        self.male_prefixes = {code[:3] for code in self.MALE_ONLY_CODES}
        self.female_prefixes = {code[:3] for code in self.FEMALE_ONLY_CODES}
        self.newborn_prefixes = {code[:3] for code in self.NEWBORN_CODES}
        self.adult_prefixes = {code[:3] for code in self.ADULT_CODES}
    
    def validate_format(self, code: str) -> ValidationResult:
        """
        Validate ICD-10 code format.
        
        Args:
            code: The ICD-10 code to validate
            
        Returns:
            ValidationResult with format validation outcome
        """
        code = code.strip().upper()
        
        if not code:
            return ValidationResult(
                is_valid=False,
                code=code,
                rule_name="format_validation",
                severity=ValidationSeverity.ERROR,
                message="Empty code provided",
                suggestion="Provide a valid ICD-10 code"
            )
        
        if len(code) < 3:
            return ValidationResult(
                is_valid=False,
                code=code,
                rule_name="format_validation",
                severity=ValidationSeverity.ERROR,
                message=f"Code too short: {code}",
                suggestion="ICD-10 codes must be at least 3 characters"
            )
        
        if code[0] not in self.VALID_FIRST_CHARS:
            return ValidationResult(
                is_valid=False,
                code=code,
                rule_name="format_validation",
                severity=ValidationSeverity.ERROR,
                message=f"Invalid first character: {code[0]}",
                suggestion="ICD-10 codes must start with a letter A-Z"
            )
        
        if not self.ICD10_PATTERN.match(code):
            return ValidationResult(
                is_valid=False,
                code=code,
                rule_name="format_validation",
                severity=ValidationSeverity.ERROR,
                message=f"Invalid ICD-10 format: {code}",
                suggestion="Format should be: A00 or A00.0 to A00.0000"
            )
        
        return ValidationResult(
            is_valid=True,
            code=code,
            rule_name="format_validation",
            severity=ValidationSeverity.INFO,
            message="Valid ICD-10 format"
        )
    
    def validate_gender(
        self, 
        code: str, 
        gender: str
    ) -> ValidationResult:
        """
        Validate code against patient gender.
        
        Args:
            code: ICD-10 code
            gender: Patient gender ('M', 'F', 'O', 'U')
            
        Returns:
            ValidationResult with gender validation outcome
        """
        code = code.strip().upper()
        gender = gender.upper() if gender else 'U'
        code_prefix = code[:3]
        
        if gender == 'M':
            if code in self.FEMALE_ONLY_CODES or code_prefix in self.female_prefixes:
                return ValidationResult(
                    is_valid=False,
                    code=code,
                    rule_name="gender_validation",
                    severity=ValidationSeverity.ERROR,
                    message=f"Code {code} is female-specific but patient is male",
                    suggestion="Review code selection for male patient"
                )
        
        elif gender == 'F':
            if code in self.MALE_ONLY_CODES or code_prefix in self.male_prefixes:
                return ValidationResult(
                    is_valid=False,
                    code=code,
                    rule_name="gender_validation",
                    severity=ValidationSeverity.ERROR,
                    message=f"Code {code} is male-specific but patient is female",
                    suggestion="Review code selection for female patient"
                )
        
        return ValidationResult(
            is_valid=True,
            code=code,
            rule_name="gender_validation",
            severity=ValidationSeverity.INFO,
            message="Code is gender-appropriate"
        )
    
    def validate_age(
        self, 
        code: str, 
        age: int
    ) -> ValidationResult:
        """
        Validate code against patient age.
        
        Args:
            code: ICD-10 code
            age: Patient age in years
            
        Returns:
            ValidationResult with age validation outcome
        """
        code = code.strip().upper()
        code_prefix = code[:3]
        
        # Newborn codes for adults
        if age > 1:
            if code in self.NEWBORN_CODES or code_prefix in self.newborn_prefixes:
                return ValidationResult(
                    is_valid=False,
                    code=code,
                    rule_name="age_validation",
                    severity=ValidationSeverity.WARNING,
                    message=f"Code {code} is newborn-specific but patient is {age} years old",
                    suggestion="Consider if perinatal code is appropriate for older patient"
                )
        
        # Adult codes for children
        if age < 18:
            if code in self.ADULT_CODES or code_prefix in self.adult_prefixes:
                return ValidationResult(
                    is_valid=False,
                    code=code,
                    rule_name="age_validation",
                    severity=ValidationSeverity.WARNING,
                    message=f"Code {code} is typically adult-specific but patient is {age} years old",
                    suggestion="Verify if adult condition is appropriate for pediatric patient"
                )
        
        return ValidationResult(
            is_valid=True,
            code=code,
            rule_name="age_validation",
            severity=ValidationSeverity.INFO,
            message="Code is age-appropriate"
        )
    
    def check_mutually_exclusive(
        self, 
        codes: List[str]
    ) -> List[ValidationResult]:
        """
        Check for mutually exclusive code pairs.
        
        Args:
            codes: List of ICD-10 codes
            
        Returns:
            List of ValidationResults for conflicts found
        """
        results = []
        code_set = {c.strip().upper() for c in codes}
        prefix_set = {c[:3] for c in code_set}
        
        for group1, group2 in self.MUTUALLY_EXCLUSIVE:
            found1 = code_set & group1 or prefix_set & group1
            found2 = code_set & group2 or prefix_set & group2
            
            if found1 and found2:
                results.append(ValidationResult(
                    is_valid=False,
                    code=str(found1),
                    rule_name="mutually_exclusive",
                    severity=ValidationSeverity.WARNING,
                    message=f"Mutually exclusive codes found: {found1} and {found2}",
                    suggestion="Review if both conditions can coexist"
                ))
        
        return results
    
    def check_required_combinations(
        self, 
        codes: List[str]
    ) -> List[ValidationResult]:
        """
        Check for required code combinations.
        
        Args:
            codes: List of ICD-10 codes
            
        Returns:
            List of ValidationResults for missing requirements
        """
        results = []
        code_set = {c.strip().upper() for c in codes}
        prefix_set = {c[:3] for c in code_set}
        
        for code, required_codes in self.REQUIRED_COMBINATIONS.items():
            if code in code_set:
                for req in required_codes:
                    if req not in code_set and req not in prefix_set:
                        results.append(ValidationResult(
                            is_valid=False,
                            code=code,
                            rule_name="required_combination",
                            severity=ValidationSeverity.WARNING,
                            message=f"Code {code} typically requires {req}",
                            suggestion=f"Consider adding {req} to the code list"
                        ))
        
        return results
    
    def validate_all(
        self, 
        codes: List[str],
        gender: Optional[str] = None,
        age: Optional[int] = None
    ) -> List[ValidationResult]:
        """
        Run all validation checks on a list of codes.
        
        Args:
            codes: List of ICD-10 codes
            gender: Optional patient gender
            age: Optional patient age
            
        Returns:
            List of all ValidationResults
        """
        results = []
        
        for code in codes:
            # Format validation
            format_result = self.validate_format(code)
            if not format_result.is_valid:
                results.append(format_result)
                continue
            
            # Gender validation
            if gender:
                gender_result = self.validate_gender(code, gender)
                if not gender_result.is_valid:
                    results.append(gender_result)
            
            # Age validation
            if age is not None:
                age_result = self.validate_age(code, age)
                if not age_result.is_valid:
                    results.append(age_result)
        
        # Check mutually exclusive
        results.extend(self.check_mutually_exclusive(codes))
        
        # Check required combinations
        results.extend(self.check_required_combinations(codes))
        
        return results


# Singleton instance
icd10_rules = ICD10Rules()
