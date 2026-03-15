"""
Rule-based validation service for ICD-10 and CPT codes.
"""
import re
from typing import List, Dict, Optional, Set, Tuple
from loguru import logger
from app.models.schemas import (
    ValidationRequest,
    ValidationResponse,
    ValidationIssue,
    ValidationStatus,
    Gender
)


class RuleValidatorService:
    """
    Rule-based validation engine for medical codes.
    Validates ICD-10 codes, CPT codes, and their combinations.
    """
    
    def __init__(self):
        # ICD-10 code patterns
        self.icd10_pattern = re.compile(r'^[A-Z]\d{2}(\.\d{1,4})?$')
        
        # CPT code pattern (5 digits, optionally with modifier)
        self.cpt_pattern = re.compile(r'^\d{5}(-\d{2})?$')
        
        # Load validation rules
        self._load_rules()
    
    def _load_rules(self):
        """Load validation rules."""
        # Gender-specific codes
        self.male_only_codes = {
            'N40', 'N40.0', 'N40.1', 'N41', 'N42', 'N43',  # Prostate
            'C61',  # Prostate cancer
            'D07.5',  # Carcinoma in situ of prostate
        }
        
        self.female_only_codes = {
            'N80', 'N81', 'N82', 'N83', 'N84', 'N85', 'N86', 'N87',  # Female genital
            'O00', 'O01', 'O02', 'O03', 'O04', 'O05', 'O06', 'O07',  # Pregnancy
            'C50', 'C51', 'C52', 'C53', 'C54', 'C55', 'C56', 'C57',  # Female cancers
        }
        
        # Age-specific rules
        self.pediatric_codes = {
            'P00', 'P01', 'P02', 'P03', 'P04', 'P05', 'P07', 'P08',  # Perinatal
            'Q00', 'Q01', 'Q02', 'Q03', 'Q04', 'Q05',  # Congenital
        }
        
        self.adult_only_codes = {
            'I10',  # Essential hypertension (rare in children)
            'K70',  # Alcoholic liver disease
            'F10',  # Alcohol-related disorders
        }
        
        # Mutually exclusive code pairs
        self.mutually_exclusive = [
            ({'I10'}, {'I11', 'I12', 'I13'}),  # HTN vs HTN with complications
            ({'E10'}, {'E11'}),  # Type 1 vs Type 2 DM
            ({'J44.0'}, {'J44.1'}),  # COPD exacerbation types
        ]
        
        # Required code combinations (code requires another code)
        self.required_combinations = {
            'E11.65': ['E11'],  # DM with hyperglycemia requires base DM code
            'I50.23': ['I50'],  # HF acute on chronic requires base HF
        }
        
        # Invalid CPT-ICD combinations
        self.invalid_cpt_icd = {
            '59400': {'Z33.1'},  # Routine prenatal visit with delivery code
        }
        
        # Code-specific E&M level rules
        self.em_complexity_rules = {
            '99215': {'min_diagnosis_count': 2, 'required_complexity': 'high'},
            '99214': {'min_diagnosis_count': 1, 'required_complexity': 'moderate'},
            '99213': {'min_diagnosis_count': 1, 'required_complexity': 'low'},
        }
        
        # Medical necessity: CPT codes that require supporting ICD categories
        self.medical_necessity_rules = {
            '93000': {'required_icd_prefixes': ['I', 'R00', 'R01', 'Q2'], 'description': 'ECG requires cardiac/circulatory diagnosis'},
            '94010': {'required_icd_prefixes': ['J', 'R06'], 'description': 'Spirometry requires respiratory diagnosis'},
            '71046': {'required_icd_prefixes': ['J', 'R05', 'R06', 'R09', 'C34'], 'description': 'Chest X-ray requires pulmonary/respiratory indication'},
            '80053': {'required_icd_prefixes': ['E', 'N18', 'R79'], 'description': 'Comprehensive metabolic panel requires metabolic/renal indication'},
            '85025': {'required_icd_prefixes': ['D', 'R71', 'C'], 'description': 'CBC requires hematologic indication'},
            '43239': {'required_icd_prefixes': ['K', 'R10', 'R11', 'C15', 'C16'], 'description': 'Upper GI endoscopy requires GI indication'},
        }
        
        # DRG-relevant high-complexity combinations  
        self.drg_complexity_indicators = {
            'MCC': {  # Major Complication/Comorbidity
                'A41.9', 'J96.01', 'N17.9', 'I50.23', 'E87.2',
                'I21.3', 'J80', 'K72.01', 'E11.10', 'A41.01'
            },
            'CC': {  # Complication/Comorbidity
                'I10', 'E11.9', 'J44.1', 'N18.3', 'I48.91',
                'E78.5', 'F32.9', 'E03.9', 'G47.33', 'K21.0'
            },
        }
        
        # Commonly duplicated codes (unbundling detection)
        self.bundled_cpt_groups = [
            {'99213', '99214', '99215'},  # Can't bill multiple E&M levels
            {'99221', '99222', '99223'},  # Can't bill multiple inpatient E&M levels
        ]
    
    def validate(self, request: ValidationRequest) -> ValidationResponse:
        """
        Validate ICD-10 and CPT code combinations.
        
        Args:
            request: Validation request with codes and patient info
            
        Returns:
            ValidationResponse with validation results
        """
        issues: List[ValidationIssue] = []
        valid_codes: List[str] = []
        invalid_codes: List[str] = []
        warnings: List[str] = []
        
        logger.info(f"Validating {len(request.icd_codes)} ICD codes")
        
        # Validate ICD-10 code format
        for code in request.icd_codes:
            format_issues = self._validate_icd_format(code)
            if format_issues:
                issues.extend(format_issues)
                invalid_codes.append(code)
            else:
                valid_codes.append(code)
        
        # Validate CPT code format
        if request.cpt_codes:
            for code in request.cpt_codes:
                format_issues = self._validate_cpt_format(code)
                if format_issues:
                    issues.extend(format_issues)
        
        # Gender consistency check
        if request.patient_gender:
            gender_issues = self._validate_gender_consistency(
                request.icd_codes,
                request.patient_gender
            )
            issues.extend(gender_issues)
        
        # Age consistency check
        if request.patient_age is not None:
            age_issues = self._validate_age_consistency(
                request.icd_codes,
                request.patient_age
            )
            issues.extend(age_issues)
        
        # Check mutually exclusive codes
        exclusive_issues = self._check_mutually_exclusive(request.icd_codes)
        issues.extend(exclusive_issues)
        
        # Check required combinations
        combination_issues = self._check_required_combinations(request.icd_codes)
        issues.extend(combination_issues)
        
        # Check CPT-ICD compatibility
        if request.cpt_codes:
            compatibility_issues = self._check_cpt_icd_compatibility(
                request.icd_codes,
                request.cpt_codes
            )
            issues.extend(compatibility_issues)
            
            # Check medical necessity
            necessity_issues = self._check_medical_necessity(
                request.icd_codes,
                request.cpt_codes
            )
            issues.extend(necessity_issues)
            
            # Check CPT unbundling / duplicates
            unbundle_issues = self._check_cpt_unbundling(request.cpt_codes)
            issues.extend(unbundle_issues)
        
        # Check for duplicate ICD codes
        duplicate_issues = self._check_duplicate_codes(request.icd_codes)
        issues.extend(duplicate_issues)
        
        # DRG complexity analysis (informational)
        drg_warnings = self._analyze_drg_complexity(request.icd_codes)
        warnings.extend(drg_warnings)
        
        # Add warnings
        warnings.extend(self._generate_warnings(request))
        
        # Determine overall validity
        error_count = sum(1 for issue in issues if issue.severity == ValidationStatus.ERROR)
        is_valid = error_count == 0
        
        logger.info(f"Validation complete: {len(issues)} issues, valid={is_valid}")
        
        return ValidationResponse(
            is_valid=is_valid,
            issues=issues,
            valid_codes=valid_codes,
            invalid_codes=invalid_codes,
            warnings=warnings
        )
    
    def _validate_icd_format(self, code: str) -> List[ValidationIssue]:
        """Validate ICD-10 code format."""
        issues = []
        
        if not code:
            issues.append(ValidationIssue(
                code=code,
                issue_type="format_error",
                message="Empty code provided",
                severity=ValidationStatus.ERROR
            ))
            return issues
        
        if not self.icd10_pattern.match(code):
            issues.append(ValidationIssue(
                code=code,
                issue_type="format_error",
                message=f"Invalid ICD-10 code format: {code}",
                severity=ValidationStatus.ERROR,
                suggestion="ICD-10 codes should be in format: A00.0 or A00"
            ))
        
        return issues
    
    def _validate_cpt_format(self, code: str) -> List[ValidationIssue]:
        """Validate CPT code format."""
        issues = []
        
        if not self.cpt_pattern.match(code):
            issues.append(ValidationIssue(
                code=code,
                issue_type="format_error",
                message=f"Invalid CPT code format: {code}",
                severity=ValidationStatus.ERROR,
                suggestion="CPT codes should be 5 digits, optionally with -XX modifier"
            ))
        
        return issues
    
    def _validate_gender_consistency(
        self, 
        icd_codes: List[str],
        gender: Gender
    ) -> List[ValidationIssue]:
        """Check gender-specific code consistency."""
        issues = []
        
        for code in icd_codes:
            code_prefix = code.split('.')[0] if '.' in code else code[:3]
            
            if gender == Gender.MALE:
                if code in self.female_only_codes or code_prefix in self.female_only_codes:
                    issues.append(ValidationIssue(
                        code=code,
                        issue_type="gender_mismatch",
                        message=f"Code {code} is typically female-specific but patient is male",
                        severity=ValidationStatus.ERROR,
                        suggestion="Review code assignment for gender appropriateness"
                    ))
            
            elif gender == Gender.FEMALE:
                if code in self.male_only_codes or code_prefix in self.male_only_codes:
                    issues.append(ValidationIssue(
                        code=code,
                        issue_type="gender_mismatch",
                        message=f"Code {code} is male-specific but patient is female",
                        severity=ValidationStatus.ERROR,
                        suggestion="Review code assignment for gender appropriateness"
                    ))
        
        return issues
    
    def _validate_age_consistency(
        self,
        icd_codes: List[str],
        age: int
    ) -> List[ValidationIssue]:
        """Check age-specific code consistency."""
        issues = []
        
        for code in icd_codes:
            code_prefix = code.split('.')[0] if '.' in code else code[:3]
            
            # Pediatric codes in adults
            if age > 18:
                if code_prefix in self.pediatric_codes:
                    issues.append(ValidationIssue(
                        code=code,
                        issue_type="age_mismatch",
                        message=f"Code {code} is pediatric/perinatal but patient is {age} years old",
                        severity=ValidationStatus.WARNING,
                        suggestion="Verify if pediatric code is appropriate for adult patient"
                    ))
            
            # Adult codes in pediatric patients
            if age < 18:
                if code_prefix in self.adult_only_codes:
                    issues.append(ValidationIssue(
                        code=code,
                        issue_type="age_mismatch",
                        message=f"Code {code} is typically adult-specific but patient is {age} years old",
                        severity=ValidationStatus.WARNING,
                        suggestion="Verify if adult code is appropriate for pediatric patient"
                    ))
        
        return issues
    
    def _check_mutually_exclusive(self, icd_codes: List[str]) -> List[ValidationIssue]:
        """Check for mutually exclusive code pairs."""
        issues = []
        code_set = set(icd_codes)
        code_prefixes = {c.split('.')[0] for c in icd_codes}
        
        for group1, group2 in self.mutually_exclusive:
            found_g1 = code_set & group1 or code_prefixes & group1
            found_g2 = code_set & group2 or code_prefixes & group2
            
            if found_g1 and found_g2:
                issues.append(ValidationIssue(
                    code=str(found_g1.pop()),
                    issue_type="mutually_exclusive",
                    message=f"Codes from mutually exclusive groups found: {found_g1} and {found_g2}",
                    severity=ValidationStatus.WARNING,
                    suggestion="Review if both code groups are appropriate"
                ))
        
        return issues
    
    def _check_required_combinations(self, icd_codes: List[str]) -> List[ValidationIssue]:
        """Check for required code combinations."""
        issues = []
        code_set = set(icd_codes)
        code_prefixes = {c.split('.')[0] for c in icd_codes}
        
        for code, required in self.required_combinations.items():
            if code in code_set:
                for req_code in required:
                    if req_code not in code_set and req_code not in code_prefixes:
                        issues.append(ValidationIssue(
                            code=code,
                            issue_type="missing_required",
                            message=f"Code {code} typically requires {req_code}",
                            severity=ValidationStatus.WARNING,
                            suggestion=f"Consider adding {req_code} to the code list"
                        ))
        
        return issues
    
    def _check_cpt_icd_compatibility(
        self,
        icd_codes: List[str],
        cpt_codes: List[str]
    ) -> List[ValidationIssue]:
        """Check CPT-ICD code compatibility."""
        issues = []
        icd_set = set(icd_codes)
        
        for cpt in cpt_codes:
            if cpt in self.invalid_cpt_icd:
                invalid_icds = self.invalid_cpt_icd[cpt]
                found_invalid = icd_set & invalid_icds
                
                if found_invalid:
                    issues.append(ValidationIssue(
                        code=cpt,
                        issue_type="incompatible_combination",
                        message=f"CPT {cpt} is incompatible with ICD codes: {found_invalid}",
                        severity=ValidationStatus.ERROR,
                        suggestion="Review CPT-ICD pairing for medical necessity"
                    ))
            
            # Check E&M complexity
            if cpt in self.em_complexity_rules:
                rules = self.em_complexity_rules[cpt]
                if len(icd_codes) < rules.get('min_diagnosis_count', 0):
                    issues.append(ValidationIssue(
                        code=cpt,
                        issue_type="complexity_mismatch",
                        message=f"E&M code {cpt} may require more diagnoses for proper support",
                        severity=ValidationStatus.WARNING,
                        suggestion="Ensure medical necessity documentation supports E&M level"
                    ))
        
        return issues
    
    def _check_medical_necessity(
        self,
        icd_codes: List[str],
        cpt_codes: List[str]
    ) -> List[ValidationIssue]:
        """Check medical necessity - procedures must have supporting diagnoses."""
        issues = []
        
        for cpt in cpt_codes:
            rule = self.medical_necessity_rules.get(cpt)
            if not rule:
                continue
            
            prefixes = rule['required_icd_prefixes']
            has_support = any(
                any(icd.startswith(p) for p in prefixes)
                for icd in icd_codes
            )
            
            if not has_support:
                issues.append(ValidationIssue(
                    code=cpt,
                    issue_type="medical_necessity",
                    message=f"CPT {cpt}: {rule['description']}",
                    severity=ValidationStatus.WARNING,
                    suggestion=f"Add a supporting diagnosis with prefix(es): {', '.join(prefixes)}"
                ))
        
        return issues
    
    def _check_cpt_unbundling(self, cpt_codes: List[str]) -> List[ValidationIssue]:
        """Detect improper unbundling of bundled CPT codes."""
        issues = []
        cpt_set = set(cpt_codes)
        
        for group in self.bundled_cpt_groups:
            found = cpt_set & group
            if len(found) > 1:
                issues.append(ValidationIssue(
                    code=str(sorted(found)),
                    issue_type="unbundling",
                    message=f"Multiple codes from the same bundled group: {sorted(found)}",
                    severity=ValidationStatus.ERROR,
                    suggestion="Only one code from this group should be billed per encounter"
                ))
        
        return issues
    
    def _check_duplicate_codes(self, icd_codes: List[str]) -> List[ValidationIssue]:
        """Detect duplicate ICD codes in the submission."""
        issues = []
        seen = set()
        for code in icd_codes:
            if code in seen:
                issues.append(ValidationIssue(
                    code=code,
                    issue_type="duplicate_code",
                    message=f"Duplicate ICD-10 code: {code}",
                    severity=ValidationStatus.WARNING,
                    suggestion="Remove the duplicate code"
                ))
            seen.add(code)
        return issues
    
    def _analyze_drg_complexity(self, icd_codes: List[str]) -> List[str]:
        """Analyze DRG complexity indicators (MCC/CC) for informational warnings."""
        warnings = []
        code_set = set(icd_codes)
        
        mcc_found = code_set & self.drg_complexity_indicators.get('MCC', set())
        cc_found = code_set & self.drg_complexity_indicators.get('CC', set())
        
        if mcc_found:
            warnings.append(
                f"DRG: {len(mcc_found)} Major Complication/Comorbidity (MCC) code(s) detected "
                f"({', '.join(sorted(mcc_found))}). Ensure documentation supports severity."
            )
        elif cc_found:
            warnings.append(
                f"DRG: {len(cc_found)} Complication/Comorbidity (CC) code(s) detected. "
                "Review if higher-specificity codes are appropriate for MCC classification."
            )
        
        if not mcc_found and not cc_found and len(icd_codes) >= 2:
            warnings.append(
                "DRG: No MCC/CC codes detected. Review if comorbidities should be captured "
                "for appropriate DRG assignment."
            )
        
        return warnings
    
    def _generate_warnings(self, request: ValidationRequest) -> List[str]:
        """Generate general warnings."""
        warnings = []
        
        # Check for high number of codes
        if len(request.icd_codes) > 10:
            warnings.append(
                f"High number of diagnosis codes ({len(request.icd_codes)}). "
                "Consider focusing on most relevant diagnoses."
            )
        
        # Check for unspecified codes
        unspecified = [c for c in request.icd_codes if c.endswith('.9')]
        if unspecified:
            warnings.append(
                f"Found {len(unspecified)} unspecified codes: {unspecified[:3]}. "
                "Consider more specific codes for better reimbursement."
            )
        
        return warnings


# Service instance
rule_validator_service = RuleValidatorService()
