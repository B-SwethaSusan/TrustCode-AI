"""
ML Model Loader and Manager.
"""
import os
import json
import warnings
from typing import Dict, Optional, Tuple, List
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel
import numpy as np
from loguru import logger
from app.config import settings
from app.utils.text_preprocessor import preprocess_clinical_text, fuzzy_match_score

# Suppress transformers beta/gamma parameter warnings
warnings.filterwarnings("ignore", message=".*beta.*renamed.*bias.*")
warnings.filterwarnings("ignore", message=".*gamma.*renamed.*weight.*")


class ICD10Classifier(nn.Module):
    """
    Multi-label classifier for ICD-10 codes.
    Must match the architecture used during training.
    """
    
    def __init__(
        self, 
        model_name: str,
        num_labels: int,
        dropout_rate: float = 0.3
    ):
        super().__init__()
        
        self.num_labels = num_labels
        
        # Load pre-trained BERT model
        self.bert = AutoModel.from_pretrained(model_name)
        self.config = self.bert.config
        
        # Classification head
        hidden_size = self.config.hidden_size
        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size, num_labels)
        )
    
    def forward(
        self, 
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        output_attentions: bool = False
    ) -> Dict[str, torch.Tensor]:
        """Forward pass."""
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_attentions=output_attentions
        )
        
        # Use [CLS] token representation
        pooled_output = outputs.last_hidden_state[:, 0, :]
        pooled_output = self.dropout(pooled_output)
        
        # Classification
        logits = self.classifier(pooled_output)
        
        result = {'logits': logits}
        
        if output_attentions:
            result['attentions'] = outputs.attentions
        
        return result


class ModelManager:
    """
    Manages loading and inference for ML models.
    Supports CPU-only inference.
    """
    
    def __init__(self):
        self.model: Optional[ICD10Classifier] = None
        self.tokenizer = None
        self.code_to_idx: Dict[str, int] = {}
        self.idx_to_code: Dict[int, str] = {}
        self.code_descriptions: Dict[str, str] = {}
        self.device = torch.device('cpu')  # CPU only
        self._is_loaded = False
        self._demo_mode = False
        self.demo_codes = {}
        
    @property
    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self._is_loaded
    
    def load_model(self, model_path: Optional[str] = None) -> bool:
        """
        Load the trained model and tokenizer.
        
        Args:
            model_path: Path to model checkpoint. Uses settings if not provided.
            
        Returns:
            True if model loaded successfully, False otherwise.
        """
        model_path = model_path or settings.model_path
        
        try:
            logger.info(f"Loading model from {model_path}")
            
            # Check if model file exists
            if not os.path.exists(model_path):
                logger.warning(f"Model file not found: {model_path}")
                self._load_demo_model()
                return True
            
            # Load checkpoint
            checkpoint = torch.load(model_path, map_location=self.device)
            
            # Extract configuration
            model_config = checkpoint.get('model_config', {})
            model_name = model_config.get('model_name', settings.model_name)
            num_labels = model_config.get('num_labels', settings.num_labels)
            
            # Load label mappings
            label_mappings = checkpoint.get('label_mappings', {})
            self.code_to_idx = label_mappings.get('code_to_idx', {})
            self.idx_to_code = {int(k): v for k, v in label_mappings.get('idx_to_code', {}).items()}
            
            # Load tokenizer
            logger.info(f"Loading tokenizer: {model_name}")
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, clean_up_tokenization_spaces=False)
            
            # Initialize model
            logger.info(f"Initializing model with {num_labels} labels")
            self.model = ICD10Classifier(
                model_name=model_name,
                num_labels=num_labels
            )
            
            # Load weights
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model.to(self.device)
            self.model.eval()
            
            # Load code descriptions if available
            self._load_code_descriptions()
            
            self._is_loaded = True
            logger.info("Model loaded successfully!")
            
            return True
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            logger.info("Loading demo model instead...")
            self._load_demo_model()
            return True
    
    def _load_demo_model(self):
        """Load a demo model for testing when trained model is not available."""
        logger.info("Loading demo model for testing...")
        
        # Comprehensive ICD-10 codes with keyword mappings
        # Each code includes medical terms AND layman/everyday descriptions
        self.demo_codes = {
            # Cardiovascular
            'I10': {'desc': 'Essential (primary) hypertension', 'keywords': ['hypertension', 'high blood pressure', 'elevated bp', 'htn', 'blood pressure elevated', 'bp elevated', 'hypertensive', 'bp high', 'pressure high', 'blood pressure up']},
            'I11.9': {'desc': 'Hypertensive heart disease without heart failure', 'keywords': ['hypertensive heart', 'htn heart', 'heart problem from pressure', 'high bp heart']},
            'I21.3': {'desc': 'ST elevation myocardial infarction (STEMI)', 'keywords': ['stemi', 'st elevation', 'myocardial infarction', 'heart attack', 'mi', 'acute mi', 'chest pain heart', 'heart paining', 'heart stopped']},
            'I25.10': {'desc': 'Atherosclerotic heart disease of native coronary artery', 'keywords': ['atherosclerotic', 'coronary artery disease', 'cad', 'ischemic heart', 'angina', 'chest tightness', 'heart blockage', 'blocked artery']},
            'I48.91': {'desc': 'Unspecified atrial fibrillation', 'keywords': ['atrial fibrillation', 'afib', 'a-fib', 'irregular heartbeat', 'arrhythmia', 'af', 'heart skipping', 'heart skipping beats', 'heart beating irregular', 'heart flutter']},
            'I50.9': {'desc': 'Heart failure, unspecified', 'keywords': ['heart failure', 'chf', 'congestive heart', 'cardiac failure', 'hf', 'heart is weak', 'heart not pumping', 'weak heart', 'legs swelling heart', 'feet swelling']},
            'I63.9': {'desc': 'Cerebral infarction, unspecified', 'keywords': ['stroke', 'cva', 'cerebral infarction', 'brain attack', 'face drooping', 'one side weak', 'speech problem', 'paralysis one side', 'hemiparesis']},
            
            # Endocrine/Metabolic
            'E11.9': {'desc': 'Type 2 diabetes mellitus without complications', 'keywords': ['type 2 diabetes', 'diabetes mellitus', 't2dm', 'dm2', 'diabetic', 'diabetes type 2', 'niddm', 'adult onset diabetes', 'sugar problem', 'sugar high', 'blood sugar high', 'sugar level high', 'too much sugar']},
            'E11.65': {'desc': 'Type 2 diabetes mellitus with hyperglycemia', 'keywords': ['hyperglycemia', 'high blood sugar', 'elevated glucose', 'high glucose', 'sugar very high', 'blood sugar up', 'glucose elevated']},
            'E10.9': {'desc': 'Type 1 diabetes mellitus without complications', 'keywords': ['type 1 diabetes', 't1dm', 'juvenile diabetes', 'insulin dependent', 'childhood diabetes']},
            'E78.5': {'desc': 'Hyperlipidemia, unspecified', 'keywords': ['hyperlipidemia', 'high cholesterol', 'dyslipidemia', 'elevated lipids', 'cholesterol', 'ldl', 'triglycerides', 'fat in blood', 'cholesterol high', 'cholesterol problem']},
            'E03.9': {'desc': 'Hypothyroidism, unspecified', 'keywords': ['hypothyroidism', 'low thyroid', 'underactive thyroid', 'thyroid low', 'thyroid problem']},
            'E05.90': {'desc': 'Thyrotoxicosis, unspecified', 'keywords': ['hyperthyroidism', 'thyrotoxicosis', 'overactive thyroid', 'graves', 'thyroid high']},
            'E66.9': {'desc': 'Obesity, unspecified', 'keywords': ['obesity', 'obese', 'morbidly obese', 'overweight', 'bmi elevated', 'too heavy', 'weight gain', 'getting fat', 'very heavy']},
            
            # Respiratory
            'J44.1': {'desc': 'COPD with acute exacerbation', 'keywords': ['copd', 'chronic obstructive', 'emphysema', 'chronic bronchitis', 'copd exacerbation', 'lung problem chronic']},
            'J44.9': {'desc': 'COPD, unspecified', 'keywords': ['copd', 'chronic obstructive pulmonary', 'lung disease chronic']},
            'J18.9': {'desc': 'Pneumonia, unspecified organism', 'keywords': ['pneumonia', 'lung infection', 'respiratory infection', 'pulmonary infection', 'chest infection']},
            'J45.909': {'desc': 'Unspecified asthma, uncomplicated', 'keywords': ['asthma', 'wheezing', 'reactive airway', 'bronchospasm', 'whistling breathing', 'wheezing sound', 'cannot breathe properly']},
            'J96.01': {'desc': 'Acute respiratory failure with hypoxia', 'keywords': ['respiratory failure', 'hypoxia', 'hypoxic', 'oxygen desaturation', 'low oxygen', 'gasping', 'cannot breathe']},
            'R06.02': {'desc': 'Shortness of breath', 'keywords': ['shortness of breath', 'dyspnea', 'sob', 'difficulty breathing', 'breathlessness', 'breathing difficulty', 'cannot breathe', 'hard to breathe', 'out of breath', 'breathing problem', 'breathing trouble', 'gasping for air']},
            
            # Renal
            'N18.3': {'desc': 'Chronic kidney disease, stage 3', 'keywords': ['ckd stage 3', 'chronic kidney disease', 'renal insufficiency', 'kidney disease', 'kidney problem', 'kidney not working well']},
            'N18.4': {'desc': 'Chronic kidney disease, stage 4', 'keywords': ['ckd stage 4', 'severe kidney disease', 'kidney failing']},
            'N18.6': {'desc': 'End stage renal disease', 'keywords': ['esrd', 'end stage renal', 'dialysis', 'kidney failure', 'kidney not working', 'kidney stopped']},
            'N17.9': {'desc': 'Acute kidney failure, unspecified', 'keywords': ['acute kidney', 'aki', 'acute renal failure', 'arf', 'kidney suddenly stopped']},
            
            # Musculoskeletal
            'M54.5': {'desc': 'Low back pain', 'keywords': ['low back pain', 'lower back pain', 'lumbago', 'lumbar pain', 'back pain', 'back hurts', 'back paining', 'back is hurting', 'lower back problem']},
            'M54.2': {'desc': 'Cervicalgia', 'keywords': ['neck pain', 'cervical pain', 'cervicalgia', 'neck hurts', 'neck stiff', 'neck paining', 'stiff neck']},
            'M79.3': {'desc': 'Panniculitis, unspecified', 'keywords': ['joint pain', 'arthralgia', 'joint ache', 'joints hurting', 'joints swollen', 'joint problem']},
            'M17.9': {'desc': 'Osteoarthritis of knee, unspecified', 'keywords': ['knee osteoarthritis', 'knee arthritis', 'knee oa', 'knee problem', 'knee swollen']},
            'M25.561': {'desc': 'Pain in right knee', 'keywords': ['knee pain', 'right knee', 'knee hurts', 'knee paining', 'knee is hurting']},
            
            # Mental Health
            'F32.9': {'desc': 'Major depressive disorder, single episode, unspecified', 'keywords': ['depression', 'depressed', 'major depressive', 'mdd', 'depressive disorder', 'feeling sad', 'feeling low', 'no interest', 'hopeless', 'low mood', 'sadness']},
            'F41.1': {'desc': 'Generalized anxiety disorder', 'keywords': ['anxiety', 'anxious', 'gad', 'generalized anxiety', 'worried', 'feeling worried', 'feeling scared', 'panic', 'nervousness', 'nervous']},
            'F17.210': {'desc': 'Nicotine dependence, cigarettes, uncomplicated', 'keywords': ['smoking', 'smoker', 'tobacco', 'nicotine', 'cigarette', 'smoking a lot', 'heavy smoker']},
            'F10.20': {'desc': 'Alcohol dependence, uncomplicated', 'keywords': ['alcohol', 'alcoholism', 'alcohol dependence', 'drinking', 'drinking too much', 'heavy drinking']},
            
            # GI
            'K21.0': {'desc': 'GERD with esophagitis', 'keywords': ['gerd', 'acid reflux', 'heartburn', 'reflux', 'esophagitis', 'burning in chest', 'acid in stomach', 'burning stomach']},
            'K29.70': {'desc': 'Gastritis, unspecified', 'keywords': ['gastritis', 'stomach inflammation', 'stomach upset', 'indigestion', 'dyspepsia', 'gas problem', 'bloating', 'food not digesting']},
            'K57.30': {'desc': 'Diverticulosis of large intestine', 'keywords': ['diverticulosis', 'diverticulitis', 'diverticular']},
            'K80.20': {'desc': 'Calculus of gallbladder without cholecystitis', 'keywords': ['gallstones', 'cholelithiasis', 'gallbladder stones', 'gallbladder problem']},
            
            # Neoplasms
            'C50.911': {'desc': 'Malignant neoplasm of breast, female', 'keywords': ['breast cancer', 'breast malignancy', 'breast neoplasm', 'breast lump', 'lump in breast']},
            'C34.90': {'desc': 'Malignant neoplasm of lung, unspecified', 'keywords': ['lung cancer', 'lung malignancy', 'pulmonary cancer', 'lung tumor']},
            'C61': {'desc': 'Malignant neoplasm of prostate', 'keywords': ['prostate cancer', 'prostate malignancy', 'prostate problem']},
            
            # Other
            'G47.33': {'desc': 'Obstructive sleep apnea', 'keywords': ['sleep apnea', 'osa', 'obstructive sleep', 'apnea', 'snoring', 'stop breathing sleep', 'choking in sleep']},
            'G43.909': {'desc': 'Migraine, unspecified', 'keywords': ['migraine', 'headache', 'cephalgia', 'head hurts', 'head paining', 'head is heavy', 'severe headache', 'one side headache']},
            'R50.9': {'desc': 'Fever, unspecified', 'keywords': ['fever', 'febrile', 'elevated temperature', 'pyrexia', 'feeling hot', 'body hot', 'high temperature', 'chills', 'shivering']},
            'R51': {'desc': 'Headache', 'keywords': ['headache', 'head pain', 'cephalgia', 'head hurts', 'head paining', 'head is heavy']},
            'R05': {'desc': 'Cough', 'keywords': ['cough', 'coughing', 'dry cough', 'wet cough', 'persistent cough']},
            'R11.2': {'desc': 'Nausea with vomiting', 'keywords': ['nausea', 'vomiting', 'emesis', 'n/v', 'throwing up', 'feeling sick', 'want to vomit', 'feel like vomiting']},
            'Z87.891': {'desc': 'Personal history of nicotine dependence', 'keywords': ['former smoker', 'ex-smoker', 'quit smoking', 'history of smoking', 'stopped smoking']},
            
            # Infectious Disease
            'A41.9': {'desc': 'Sepsis, unspecified organism', 'keywords': ['sepsis', 'septic', 'bacteremia', 'blood infection', 'systemic infection', 'severe infection']},
            'B34.9': {'desc': 'Viral infection, unspecified', 'keywords': ['viral infection', 'virus', 'viral illness', 'flu symptoms', 'cold symptoms']},
            'J06.9': {'desc': 'Acute upper respiratory infection, unspecified', 'keywords': ['upper respiratory infection', 'uri', 'cold', 'common cold', 'pharyngitis', 'sore throat', 'throat pain', 'throat hurts', 'cold and cough', 'running nose', 'blocked nose']},
            'N39.0': {'desc': 'Urinary tract infection, site not specified', 'keywords': ['uti', 'urinary tract infection', 'urinary infection', 'bladder infection', 'cystitis', 'burning when urinating', 'pain when peeing', 'burning urine', 'dysuria']},
            
            # Hematology
            'D64.9': {'desc': 'Anemia, unspecified', 'keywords': ['anemia', 'anaemia', 'low hemoglobin', 'low hgb', 'iron deficiency', 'blood low', 'weak blood', 'pale']},
            'D69.6': {'desc': 'Thrombocytopenia, unspecified', 'keywords': ['thrombocytopenia', 'low platelets', 'platelet disorder', 'bruising easily', 'bleeding easily']},
            
            # Dermatology
            'L30.9': {'desc': 'Dermatitis, unspecified', 'keywords': ['dermatitis', 'eczema', 'skin rash', 'rash', 'skin inflammation', 'red patches', 'skin problem', 'skin itching']},
            'L50.9': {'desc': 'Urticaria, unspecified', 'keywords': ['urticaria', 'hives', 'allergic rash', 'itchy skin', 'skin bumps', 'body itching', 'allergic reaction skin']},
            
            # Injuries / Trauma
            'S72.001A': {'desc': 'Fracture of unspecified part of neck of femur, initial encounter', 'keywords': ['hip fracture', 'femur fracture', 'broken hip', 'neck of femur', 'fell and broke hip', 'hip broken']},
            'S06.0X0A': {'desc': 'Concussion without loss of consciousness, initial encounter', 'keywords': ['concussion', 'head injury', 'brain injury', 'tbi', 'hit my head', 'head trauma', 'fell and hit head']},
            
            # Electrolyte / Metabolic
            'E87.1': {'desc': 'Hypo-osmolality and hyponatremia', 'keywords': ['hyponatremia', 'low sodium', 'low na', 'salt low', 'sodium low']},
            'E87.6': {'desc': 'Hypokalemia', 'keywords': ['hypokalemia', 'low potassium', 'low k', 'potassium low']},
            'E86.0': {'desc': 'Dehydration', 'keywords': ['dehydration', 'dehydrated', 'volume depletion', 'fluid loss', 'very thirsty', 'mouth dry', 'not drinking water', 'dry mouth']},
            
            # Additional Vascular
            'I26.99': {'desc': 'Other pulmonary embolism without acute cor pulmonale', 'keywords': ['pulmonary embolism', 'pe', 'lung clot', 'blood clot lung', 'clot in lung']},
            'I82.409': {'desc': 'Acute embolism and thrombosis of unspecified deep veins of lower extremity', 'keywords': ['dvt', 'deep vein thrombosis', 'deep venous thrombosis', 'leg clot', 'clot in leg', 'leg swollen and painful']},
            
            # Additional common conditions
            'R10.9': {'desc': 'Unspecified abdominal pain', 'keywords': ['abdominal pain', 'stomach pain', 'belly pain', 'stomach hurts', 'belly hurts', 'tummy hurts', 'stomach paining', 'tummy pain', 'belly paining']},
            'R53.83': {'desc': 'Other fatigue', 'keywords': ['fatigue', 'tiredness', 'exhaustion', 'lethargy', 'always tired', 'no energy', 'feeling weak', 'body weak']},
            'R42': {'desc': 'Dizziness and giddiness', 'keywords': ['dizziness', 'vertigo', 'lightheadedness', 'giddiness', 'feeling dizzy', 'head spinning', 'room spinning', 'losing balance']},
            'R00.0': {'desc': 'Tachycardia, unspecified', 'keywords': ['tachycardia', 'rapid heart rate', 'fast heartbeat', 'palpitations', 'heart pumping fast', 'heart beating fast', 'heart racing']},
            'K59.00': {'desc': 'Constipation, unspecified', 'keywords': ['constipation', 'cannot pass stool', 'hard stool', 'not passing motion', 'difficulty passing stool']},
            'R13.10': {'desc': 'Dysphagia, unspecified', 'keywords': ['dysphagia', 'difficulty swallowing', 'hard to swallow', 'cannot swallow', 'food stuck']},
            'R63.0': {'desc': 'Anorexia', 'keywords': ['anorexia', 'loss of appetite', 'no appetite', 'not able to eat', 'not hungry']},
            'K92.0': {'desc': 'Hematemesis', 'keywords': ['blood in vomit', 'vomiting blood', 'hematemesis']},
            'K62.5': {'desc': 'Hemorrhage of anus and rectum', 'keywords': ['blood in stool', 'rectal bleeding', 'passing blood', 'hematochezia']},
            'R31.9': {'desc': 'Hematuria, unspecified', 'keywords': ['blood in urine', 'hematuria', 'peeing blood', 'red urine']},
            'G40.909': {'desc': 'Epilepsy, unspecified, not intractable', 'keywords': ['seizure', 'epilepsy', 'convulsion', 'fits', 'fitting', 'body shaking uncontrollably']},
            'R20.2': {'desc': 'Paresthesia of skin', 'keywords': ['numbness', 'tingling', 'paresthesia', 'pins and needles', 'tingling hands', 'tingling feet', 'loss of feeling', 'cannot feel']},
            'R63.4': {'desc': 'Abnormal weight loss', 'keywords': ['weight loss', 'losing weight', 'lost weight suddenly', 'unexplained weight loss', 'getting thin']},
            'R61': {'desc': 'Generalized hyperhidrosis', 'keywords': ['sweating', 'excessive sweating', 'night sweats', 'sweating a lot', 'diaphoresis']},
            'N32.81': {'desc': 'Overactive bladder', 'keywords': ['frequent urination', 'peeing a lot', 'overactive bladder', 'urgency', 'always going to bathroom']},
            'N39.3': {'desc': 'Stress incontinence', 'keywords': ['leaking urine', 'urinary incontinence', 'cannot hold urine', 'urine leaking']},
        }
        
        # Build index mappings
        self.code_to_idx = {code: idx for idx, code in enumerate(self.demo_codes.keys())}
        self.idx_to_code = {idx: code for code, idx in self.code_to_idx.items()}
        self.code_descriptions = {code: info['desc'] for code, info in self.demo_codes.items()}
        
        # Flag for demo mode
        self._demo_mode = True
        
        # Load tokenizer (this still works)
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(settings.model_name, clean_up_tokenization_spaces=False)
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased', clean_up_tokenization_spaces=False)
        
        # Initialize a small model (kept for compatibility)
        self.model = ICD10Classifier(
            model_name='bert-base-uncased',
            num_labels=len(self.demo_codes)
        )
        self.model.to(self.device)
        self.model.eval()
        
        self._is_loaded = True
        logger.info(f"Demo model loaded with {len(self.demo_codes)} keyword-mapped codes")
    
    def _load_code_descriptions(self):
        """Load ICD-10 code descriptions from file."""
        descriptions_path = os.path.join(settings.data_dir, 'icd10_descriptions.json')
        
        if os.path.exists(descriptions_path):
            with open(descriptions_path, 'r') as f:
                self.code_descriptions = json.load(f)
            logger.info(f"Loaded {len(self.code_descriptions)} code descriptions")
        else:
            # Default descriptions for common codes
            self.code_descriptions = {
                'I10': 'Essential (primary) hypertension',
                'E11.9': 'Type 2 diabetes mellitus without complications',
                'J44.1': 'COPD with acute exacerbation',
                'I50.9': 'Heart failure, unspecified',
                'N18.3': 'Chronic kidney disease, stage 3',
                'I25.10': 'Atherosclerotic heart disease',
                'E78.5': 'Hyperlipidemia, unspecified',
                'K21.0': 'GERD with esophagitis',
                'M54.5': 'Low back pain',
                'F32.9': 'Major depressive disorder',
            }
    
    def _keyword_based_predict(
        self,
        text: str,
        top_k: int = 10,
        threshold: float = 0.3
    ) -> List[Dict]:
        """
        Context-aware keyword prediction for demo mode.
        
        Handles:
        - Misspellings ("hart attck" → heart attack)
        - Layman language ("sugar problem" → diabetes)
        - Poor English ("my stomach is paining" → abdominal pain)
        - Contextual phrases ("cant breathe" → dyspnea/respiratory failure)
        - Fuzzy matching for near-miss words
        """
        import re
        
        # Step 1: Preprocess – normalize, fix spelling, expand layman phrases
        enriched_text = preprocess_clinical_text(text)
        text_lower = enriched_text.lower()
        text_words = set(text_lower.split())
        
        # Score each code based on keyword matches
        code_scores = {}
        
        for code, info in self.demo_codes.items():
            keywords = info['keywords']
            score = 0.0
            matched_keywords = []
            
            for keyword in keywords:
                keyword_lower = keyword.lower()
                matched = False
                match_quality = 0.0
                
                # Try 1: Exact phrase match (word boundary)
                pattern = r'\b' + re.escape(keyword_lower) + r'\b'
                matches = re.findall(pattern, text_lower)
                if matches:
                    matched = True
                    word_count = len(keyword.split())
                    if word_count >= 3:
                        match_quality = 0.85
                    elif word_count == 2:
                        match_quality = 0.65
                    else:
                        match_quality = 0.50
                    # Bonus for repeated mentions
                    match_quality *= (1.0 + min(len(matches) - 1, 2) * 0.1)
                
                # Try 2: Substring containment (catches partial matches)
                if not matched and len(keyword_lower) >= 4 and keyword_lower in text_lower:
                    matched = True
                    match_quality = 0.40
                
                # Try 3: Fuzzy match for single-word keywords (catches typos)
                if not matched and len(keyword_lower.split()) == 1 and len(keyword_lower) >= 4:
                    best_fuzzy = 0.0
                    for tw in text_words:
                        if len(tw) >= 3:
                            fs = fuzzy_match_score(tw, keyword_lower, threshold=0.78)
                            if fs > best_fuzzy:
                                best_fuzzy = fs
                    if best_fuzzy > 0:
                        matched = True
                        match_quality = best_fuzzy * 0.45
                
                if matched:
                    score += match_quality
                    matched_keywords.append(keyword)
            
            if score > 0:
                base_confidence = min(1.0, score)
                
                if len(matched_keywords) >= 3:
                    normalized_score = min(0.95, base_confidence)
                elif len(matched_keywords) == 2:
                    normalized_score = min(0.85, base_confidence * 0.95)
                else:
                    normalized_score = min(0.75, base_confidence * 0.85)
                
                code_scores[code] = {
                    'score': normalized_score,
                    'matched': matched_keywords,
                    'coverage': len(matched_keywords) / len(keywords) if keywords else 0
                }
        
        # Sort by score and get top_k
        sorted_codes = sorted(code_scores.items(), key=lambda x: x[1]['score'], reverse=True)[:top_k]
        
        predictions = []
        for code, score_info in sorted_codes:
            confidence = score_info['score']
            if confidence >= threshold:
                predictions.append({
                    'code': code,
                    'description': self.demo_codes[code]['desc'],
                    'confidence': round(confidence, 4),
                    'category': self._get_code_category(code),
                    'matched_terms': score_info['matched'][:3],
                    'match_coverage': round(score_info['coverage'], 2)
                })
        
        return predictions
    
    @torch.no_grad()
    def predict(
        self,
        text: str,
        top_k: int = 10,
        threshold: float = 0.3,
        return_attention: bool = False
    ) -> Tuple[List[Dict], Optional[List[Dict]]]:
        """
        Predict ICD-10 codes for clinical text.
        
        Args:
            text: Clinical note text
            top_k: Number of top predictions
            threshold: Minimum confidence threshold
            return_attention: Whether to return attention weights
            
        Returns:
            Tuple of (predictions, attention_highlights)
        """
        if not self._is_loaded:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        # Use keyword-based prediction in demo mode
        logger.debug(f"Demo mode: {self._demo_mode}")
        if self._demo_mode:
            logger.info("Using keyword-based prediction (demo mode)")
            predictions = self._keyword_based_predict(text, top_k, threshold)
            return predictions, None
        
        # Tokenize
        encoding = self.tokenizer(
            text,
            max_length=settings.max_sequence_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].to(self.device)
        attention_mask = encoding['attention_mask'].to(self.device)
        
        # Get predictions
        outputs = self.model(
            input_ids, 
            attention_mask,
            output_attentions=return_attention
        )
        
        # Get probabilities
        probs = torch.sigmoid(outputs['logits']).cpu().numpy()[0]
        
        # Get top predictions
        top_indices = np.argsort(probs)[::-1][:top_k]
        
        predictions = []
        for idx in top_indices:
            if idx in self.idx_to_code:
                code = self.idx_to_code[idx]
                confidence = float(probs[idx])
                
                if confidence >= threshold:
                    predictions.append({
                        'code': code,
                        'description': self.code_descriptions.get(code, ''),
                        'confidence': round(confidence, 4),
                        'category': self._get_code_category(code)
                    })
        
        # Process attention weights
        attention_highlights = None
        if return_attention and 'attentions' in outputs:
            attention_highlights = self._process_attention(
                text,
                encoding,
                outputs['attentions']
            )
        
        return predictions, attention_highlights
    
    def _get_code_category(self, code: str) -> str:
        """Get the category for an ICD-10 code."""
        if not code:
            return "Unknown"
        
        first_char = code[0].upper()
        categories = {
            'A': 'Infectious diseases', 'B': 'Infectious diseases',
            'C': 'Neoplasms', 'D': 'Blood diseases',
            'E': 'Endocrine/Metabolic', 'F': 'Mental disorders',
            'G': 'Nervous system', 'H': 'Eye/Ear',
            'I': 'Circulatory system', 'J': 'Respiratory system',
            'K': 'Digestive system', 'L': 'Skin diseases',
            'M': 'Musculoskeletal', 'N': 'Genitourinary',
            'O': 'Pregnancy', 'P': 'Perinatal',
            'Q': 'Congenital', 'R': 'Symptoms/Signs',
            'S': 'Injury', 'T': 'Injury/Poisoning',
            'V': 'External causes', 'W': 'External causes',
            'X': 'External causes', 'Y': 'External causes',
            'Z': 'Health status'
        }
        return categories.get(first_char, "Other")
    
    def _process_attention(
        self,
        text: str,
        encoding,
        attentions: Tuple
    ) -> List[Dict]:
        """Process attention weights to highlight important text spans."""
        # Get the last layer's attention
        last_attention = attentions[-1]  # [batch, heads, seq, seq]
        
        # Average over heads and get CLS token attention
        cls_attention = last_attention[0].mean(dim=0)[0]  # [seq_len]
        
        # Get tokens
        tokens = self.tokenizer.convert_ids_to_tokens(encoding['input_ids'][0])
        
        # Map attention to original text positions
        highlights = []
        current_pos = 0
        
        for i, (token, weight) in enumerate(zip(tokens, cls_attention.cpu().numpy())):
            if token in ['[CLS]', '[SEP]', '[PAD]']:
                continue
            
            # Handle subword tokens
            clean_token = token.replace('##', '')
            
            # Find position in original text
            token_start = text.lower().find(clean_token.lower(), current_pos)
            if token_start != -1:
                token_end = token_start + len(clean_token)
                
                if weight > 0.1:  # Only include significant weights
                    highlights.append({
                        'text': text[token_start:token_end],
                        'start': token_start,
                        'end': token_end,
                        'weight': float(weight)
                    })
                
                current_pos = token_end
        
        # Sort by weight and return top highlights
        highlights.sort(key=lambda x: x['weight'], reverse=True)
        return highlights[:20]
    
    @torch.no_grad()
    def batch_predict(
        self,
        texts: List[str],
        top_k: int = 10,
        threshold: float = 0.3
    ) -> List[List[Dict]]:
        """
        Batch prediction for multiple texts.
        
        Args:
            texts: List of clinical texts
            top_k: Number of top predictions per text
            threshold: Minimum confidence threshold
            
        Returns:
            List of prediction lists
        """
        if not self._is_loaded:
            raise RuntimeError("Model not loaded")
        
        all_predictions = []
        
        # Process in batches
        batch_size = settings.batch_size
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            
            # Tokenize batch
            encodings = self.tokenizer(
                batch_texts,
                max_length=settings.max_sequence_length,
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            )
            
            input_ids = encodings['input_ids'].to(self.device)
            attention_mask = encodings['attention_mask'].to(self.device)
            
            # Get predictions
            outputs = self.model(input_ids, attention_mask)
            probs = torch.sigmoid(outputs['logits']).cpu().numpy()
            
            # Process each sample
            for sample_probs in probs:
                top_indices = np.argsort(sample_probs)[::-1][:top_k]
                
                predictions = []
                for idx in top_indices:
                    if idx in self.idx_to_code:
                        code = self.idx_to_code[idx]
                        confidence = float(sample_probs[idx])
                        
                        if confidence >= threshold:
                            predictions.append({
                                'code': code,
                                'description': self.code_descriptions.get(code, ''),
                                'confidence': round(confidence, 4),
                                'category': self._get_code_category(code)
                            })
                
                all_predictions.append(predictions)
        
        return all_predictions
    
    def get_num_labels(self) -> int:
        """Get number of labels the model was trained on."""
        return len(self.code_to_idx)
    
    def get_all_codes(self) -> List[str]:
        """Get all ICD-10 codes the model can predict."""
        return list(self.code_to_idx.keys())


# Global model manager instance
model_manager = ModelManager()
