"""
MedDRA Term Prediction Service using Transformer Models.

Uses efficient transformer models for semantic similarity matching
between patient conditions and MedDRA dictionary terms.
"""
import os
import json
import time
from typing import List, Dict, Optional, Tuple, Any
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
from loguru import logger
from app.config import settings
from app.utils.text_preprocessor import preprocess_clinical_text, fuzzy_match_score


class MedDRATermPredictor:
    """
    Service for predicting MedDRA terms from patient condition descriptions.
    
    Uses sentence transformers and biomedical language models for accurate
    semantic matching between clinical text and MedDRA terminology.
    """
    
    # Efficient biomedical transformer models (ranked by efficiency and accuracy)
    SUPPORTED_MODELS = {
        "pubmedbert": "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext",
        "biobert": "dmis-lab/biobert-base-cased-v1.2",
        "clinicalbert": "emilyalsentzer/Bio_ClinicalBERT",
        "sapbert": "cambridgeltl/SapBERT-from-PubMedBERT-fulltext",
        "minilm": "sentence-transformers/all-MiniLM-L6-v2",
        "mpnet": "sentence-transformers/all-mpnet-base-v2",
    }
    
    DEFAULT_MODEL = "pubmedbert"
    
    def __init__(
        self,
        model_name: str = None,
        meddra_path: str = None,
        device: str = None
    ):
        """
        Initialize the MedDRA predictor.
        
        Args:
            model_name: Name of transformer model to use
            meddra_path: Path to MedDRA terms JSON file
            device: Device to run model on ('cpu' or 'cuda')
        """
        self.model_name = model_name or self.DEFAULT_MODEL
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.model = None
        self.tokenizer = None
        self.meddra_terms: List[Dict] = []
        self.term_embeddings: Optional[np.ndarray] = None
        self._is_loaded = False
        self._model_version = settings.app_version
        
        # Find MedDRA path after initializing attributes
        self.meddra_path = meddra_path or self._find_meddra_path()
        
        logger.info(f"MedDRA predictor initialized (device: {self.device})")
    
    def _find_meddra_path(self) -> str:
        """Find the MedDRA terms file in known locations."""
        # Try multiple locations for the MedDRA file
        possible_paths = [
            os.path.join(settings.data_dir, "meddra_terms.json"),  # ./data/
            os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))), "data", "meddra_terms.json"),  # project root/data/
            os.path.join(os.path.dirname(__file__), "..", "..", "..", "data", "meddra_terms.json"),  # relative from services
            "../data/meddra_terms.json",  # parent data folder
        ]
        
        for path in possible_paths:
            abs_path = os.path.abspath(path)
            if os.path.exists(abs_path):
                logger.info(f"Found MedDRA file at: {abs_path}")
                return abs_path
        
        # Return default path if not found
        return os.path.join(settings.data_dir, "meddra_terms.json")
    
    @property
    def is_loaded(self) -> bool:
        """Check if model and MedDRA data are loaded."""
        return self._is_loaded
    
    def get_model_path(self) -> str:
        """Get the full model path for the selected model."""
        return self.SUPPORTED_MODELS.get(
            self.model_name, 
            self.SUPPORTED_MODELS[self.DEFAULT_MODEL]
        )
    
    def load(self) -> bool:
        """
        Load the transformer model and MedDRA terminology.
        
        Returns:
            True if loaded successfully
        """
        try:
            # Load MedDRA terms
            self._load_meddra_terms()
            
            # Load transformer model
            self._load_transformer_model()
            
            # Pre-compute MedDRA term embeddings
            self._compute_term_embeddings()
            
            self._is_loaded = True
            logger.info(f"MedDRA predictor loaded successfully with {len(self.meddra_terms)} terms")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load MedDRA predictor: {e}")
            self._is_loaded = False
            return False
    
    def _load_meddra_terms(self) -> None:
        """Load MedDRA terminology from JSON file."""
        if not os.path.exists(self.meddra_path):
            logger.warning(f"MedDRA file not found: {self.meddra_path}, using demo terms")
            self._load_demo_terms()
            return
        
        with open(self.meddra_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            self.meddra_terms = data.get('terms', [])
        
        logger.info(f"Loaded {len(self.meddra_terms)} MedDRA terms")
    
    def _load_demo_terms(self) -> None:
        """Load expanded demo terms if MedDRA file not available."""
        self.meddra_terms = [
            {
                "llt_code": "10019211", "llt_name": "Headache",
                "pt_code": "10019211", "pt_name": "Headache",
                "hlt_code": "10019231", "hlt_name": "Headaches NEC",
                "hlgt_code": "10019223", "hlgt_name": "Headaches",
                "soc_code": "10029205", "soc_name": "Nervous system disorders",
                "synonyms": ["cephalalgia", "head pain", "cephalgia", "head hurts", "head paining", "head is heavy", "migraine", "severe headache"]
            },
            {
                "llt_code": "10028813", "llt_name": "Nausea",
                "pt_code": "10028813", "pt_name": "Nausea",
                "hlt_code": "10028817", "hlt_name": "Nausea and vomiting symptoms",
                "hlgt_code": "10017944", "hlgt_name": "Gastrointestinal signs and symptoms",
                "soc_code": "10017947", "soc_name": "Gastrointestinal disorders",
                "synonyms": ["feeling sick", "queasy", "nauseous", "want to vomit", "feel like vomiting", "stomach upset"]
            },
            {
                "llt_code": "10016558", "llt_name": "Fatigue",
                "pt_code": "10016558", "pt_name": "Fatigue",
                "hlt_code": "10016561", "hlt_name": "Fatigue and asthenia",
                "hlgt_code": "10018065", "hlgt_name": "General system disorders NEC",
                "soc_code": "10018065", "soc_name": "General disorders and administration site conditions",
                "synonyms": ["tiredness", "exhaustion", "lethargy", "always tired", "no energy", "feeling weak", "body weak"]
            },
            {
                "llt_code": "10047700", "llt_name": "Vomiting",
                "pt_code": "10047700", "pt_name": "Vomiting",
                "hlt_code": "10028817", "hlt_name": "Nausea and vomiting symptoms",
                "hlgt_code": "10017944", "hlgt_name": "Gastrointestinal signs and symptoms",
                "soc_code": "10017947", "soc_name": "Gastrointestinal disorders",
                "synonyms": ["emesis", "throwing up", "puking", "being sick"]
            },
            {
                "llt_code": "10012735", "llt_name": "Diarrhoea",
                "pt_code": "10012735", "pt_name": "Diarrhoea",
                "hlt_code": "10012740", "hlt_name": "Diarrhoea (excl infective)",
                "hlgt_code": "10017944", "hlgt_name": "Gastrointestinal signs and symptoms",
                "soc_code": "10017947", "soc_name": "Gastrointestinal disorders",
                "synonyms": ["diarrhea", "loose stools", "watery stools", "loose motions", "running stomach", "frequent stools"]
            },
            {
                "llt_code": "10013573", "llt_name": "Dizziness",
                "pt_code": "10013573", "pt_name": "Dizziness",
                "hlt_code": "10013576", "hlt_name": "Dizziness and vertigo",
                "hlgt_code": "10029205", "hlgt_name": "Neurological disorders NEC",
                "soc_code": "10029205", "soc_name": "Nervous system disorders",
                "synonyms": ["vertigo", "lightheadedness", "giddiness", "feeling dizzy", "head spinning", "room spinning", "losing balance"]
            },
            {
                "llt_code": "10037660", "llt_name": "Pyrexia",
                "pt_code": "10037660", "pt_name": "Pyrexia",
                "hlt_code": "10015145", "hlt_name": "Febrile disorders",
                "hlgt_code": "10018065", "hlgt_name": "General system disorders NEC",
                "soc_code": "10018065", "soc_name": "General disorders and administration site conditions",
                "synonyms": ["fever", "elevated temperature", "febrile", "feeling hot", "body hot", "high temperature", "chills", "shivering"]
            },
            {
                "llt_code": "10011224", "llt_name": "Cough",
                "pt_code": "10011224", "pt_name": "Cough",
                "hlt_code": "10011228", "hlt_name": "Coughing and associated symptoms",
                "hlgt_code": "10038739", "hlgt_name": "Respiratory tract signs and symptoms",
                "soc_code": "10038738", "soc_name": "Respiratory, thoracic and mediastinal disorders",
                "synonyms": ["coughing", "tussis", "dry cough", "wet cough", "persistent cough"]
            },
            {
                "llt_code": "10013968", "llt_name": "Dyspnoea",
                "pt_code": "10013968", "pt_name": "Dyspnoea",
                "hlt_code": "10013971", "hlt_name": "Breathing abnormalities",
                "hlgt_code": "10038739", "hlgt_name": "Respiratory tract signs and symptoms",
                "soc_code": "10038738", "soc_name": "Respiratory, thoracic and mediastinal disorders",
                "synonyms": ["dyspnea", "shortness of breath", "breathlessness", "cannot breathe", "hard to breathe", "breathing problem", "out of breath", "gasping"]
            },
            {
                "llt_code": "10008479", "llt_name": "Chest pain",
                "pt_code": "10008479", "pt_name": "Chest pain",
                "hlt_code": "10008481", "hlt_name": "Chest and thorax pain",
                "hlgt_code": "10018065", "hlgt_name": "General system disorders NEC",
                "soc_code": "10018065", "soc_name": "General disorders and administration site conditions",
                "synonyms": ["thoracic pain", "chest discomfort", "substernal pain", "chest hurts", "chest is paining", "chest tightness"]
            },
            {
                "llt_code": "10037087", "llt_name": "Pruritus",
                "pt_code": "10037087", "pt_name": "Pruritus",
                "hlt_code": "10037090", "hlt_name": "Pruritus NEC",
                "hlgt_code": "10040785", "hlgt_name": "Epidermal and dermal conditions",
                "soc_code": "10040785", "soc_name": "Skin and subcutaneous tissue disorders",
                "synonyms": ["itching", "itchy skin", "itch", "skin itching", "body itching", "scratching"]
            },
            {
                "llt_code": "10037844", "llt_name": "Rash",
                "pt_code": "10037844", "pt_name": "Rash",
                "hlt_code": "10037868", "hlt_name": "Rashes, eruptions and exanthems NEC",
                "hlgt_code": "10040785", "hlgt_name": "Epidermal and dermal conditions",
                "soc_code": "10040785", "soc_name": "Skin and subcutaneous tissue disorders",
                "synonyms": ["skin eruption", "exanthem", "skin rash", "red patches", "skin bumps", "skin problem"]
            },
            {
                "llt_code": "10022086", "llt_name": "Insomnia",
                "pt_code": "10022086", "pt_name": "Insomnia",
                "hlt_code": "10022093", "hlt_name": "Insomnia and disturbances of initiation and maintenance of sleep",
                "hlgt_code": "10037175", "hlgt_name": "Psychiatric and behavioural symptoms NEC",
                "soc_code": "10037175", "soc_name": "Psychiatric disorders",
                "synonyms": ["sleeplessness", "difficulty sleeping", "sleep disturbance", "cannot sleep", "not sleeping", "trouble sleeping"]
            },
            {
                "llt_code": "10002855", "llt_name": "Anxiety",
                "pt_code": "10002855", "pt_name": "Anxiety",
                "hlt_code": "10002859", "hlt_name": "Anxiety disorders and symptoms",
                "hlgt_code": "10037175", "hlgt_name": "Psychiatric and behavioural symptoms NEC",
                "soc_code": "10037175", "soc_name": "Psychiatric disorders",
                "synonyms": ["anxiousness", "nervousness", "worried", "feeling worried", "feeling scared", "panic", "nervous"]
            },
            {
                "llt_code": "10012378", "llt_name": "Depression",
                "pt_code": "10012378", "pt_name": "Depression",
                "hlt_code": "10012381", "hlt_name": "Depressed mood disorders and disturbances",
                "hlgt_code": "10037175", "hlgt_name": "Psychiatric and behavioural symptoms NEC",
                "soc_code": "10037175", "soc_name": "Psychiatric disorders",
                "synonyms": ["depressed mood", "low mood", "sadness", "feeling sad", "feeling low", "hopeless", "no interest"]
            },
            {
                "llt_code": "10002034", "llt_name": "Anaemia",
                "pt_code": "10002034", "pt_name": "Anaemia",
                "hlt_code": "10002059", "hlt_name": "Anaemias NEC",
                "hlgt_code": "10002070", "hlgt_name": "Anaemias nonhaemolytic and marrow depression",
                "soc_code": "10005329", "soc_name": "Blood and lymphatic system disorders",
                "synonyms": ["anemia", "low hemoglobin", "low haemoglobin", "weak blood", "blood low", "pale", "iron deficiency"]
            },
            {
                "llt_code": "10020772", "llt_name": "Hypertension",
                "pt_code": "10020772", "pt_name": "Hypertension",
                "hlt_code": "10047065", "hlt_name": "Vascular hypertensive disorders NEC",
                "hlgt_code": "10047059", "hlgt_name": "Vascular hypertensive disorders",
                "soc_code": "10047065", "soc_name": "Vascular disorders",
                "synonyms": ["high blood pressure", "elevated blood pressure", "htn", "bp high", "pressure high", "blood pressure up"]
            },
            {
                "llt_code": "10020112", "llt_name": "Hypotension",
                "pt_code": "10020112", "pt_name": "Hypotension",
                "hlt_code": "10047063", "hlt_name": "Vascular hypotensive disorders",
                "hlgt_code": "10047059", "hlgt_name": "Vascular hypotensive disorders",
                "soc_code": "10047065", "soc_name": "Vascular disorders",
                "synonyms": ["low blood pressure", "orthostatic hypotension", "bp low", "pressure low", "blood pressure down"]
            },
            {
                "llt_code": "10000081", "llt_name": "Abdominal pain",
                "pt_code": "10000081", "pt_name": "Abdominal pain",
                "hlt_code": "10000084", "hlt_name": "Abdominal pain and gastrointestinal pain",
                "hlgt_code": "10017944", "hlgt_name": "Gastrointestinal signs and symptoms",
                "soc_code": "10017947", "soc_name": "Gastrointestinal disorders",
                "synonyms": ["stomach pain", "belly pain", "abdominal discomfort", "tummy pain", "stomach hurts", "belly hurts", "tummy hurts", "stomach paining"]
            },
            {
                "llt_code": "10003239", "llt_name": "Arthralgia",
                "pt_code": "10003239", "pt_name": "Arthralgia",
                "hlt_code": "10003246", "hlt_name": "Joint related signs and symptoms",
                "hlgt_code": "10028395", "hlgt_name": "Musculoskeletal and connective tissue signs and symptoms",
                "soc_code": "10028395", "soc_name": "Musculoskeletal and connective tissue disorders",
                "synonyms": ["joint pain", "joint ache", "articular pain", "joints hurting", "joints swollen", "joint problem"]
            },
            {
                "llt_code": "10028411", "llt_name": "Myalgia",
                "pt_code": "10028411", "pt_name": "Myalgia",
                "hlt_code": "10028418", "hlt_name": "Muscle pains",
                "hlgt_code": "10028395", "hlgt_name": "Musculoskeletal and connective tissue signs and symptoms",
                "soc_code": "10028395", "soc_name": "Musculoskeletal and connective tissue disorders",
                "synonyms": ["muscle pain", "muscular pain", "muscle ache", "muscles hurting", "body pain", "body ache"]
            },
            {
                "llt_code": "10030124", "llt_name": "Oedema peripheral",
                "pt_code": "10030124", "pt_name": "Oedema peripheral",
                "hlt_code": "10030131", "hlt_name": "Oedema NEC",
                "hlgt_code": "10018065", "hlgt_name": "General system disorders NEC",
                "soc_code": "10018065", "soc_name": "General disorders and administration site conditions",
                "synonyms": ["peripheral edema", "swelling legs", "leg swelling", "ankle swelling", "feet swelling", "legs swelling", "ankles swollen"]
            },
            {
                "llt_code": "10040753", "llt_name": "Tachycardia",
                "pt_code": "10040753", "pt_name": "Tachycardia",
                "hlt_code": "10040757", "hlt_name": "Rate and rhythm disorders NEC",
                "hlgt_code": "10007521", "hlgt_name": "Cardiac arrhythmias",
                "soc_code": "10007541", "soc_name": "Cardiac disorders",
                "synonyms": ["rapid heart rate", "fast heartbeat", "palpitations", "heart pumping fast", "heart beating fast", "heart racing"]
            },
            {
                "llt_code": "10019663", "llt_name": "Hepatotoxicity",
                "pt_code": "10019663", "pt_name": "Hepatotoxicity",
                "hlt_code": "10019670", "hlt_name": "Hepatocellular damage and hepatitis NEC",
                "hlgt_code": "10019799", "hlgt_name": "Hepatobiliary investigations",
                "soc_code": "10019805", "soc_name": "Hepatobiliary disorders",
                "synonyms": ["liver toxicity", "liver damage", "liver injury", "liver problem", "liver not working"]
            },
            {
                "llt_code": "10029155", "llt_name": "Nephrotoxicity",
                "pt_code": "10029155", "pt_name": "Nephrotoxicity",
                "hlt_code": "10038382", "hlt_name": "Renal disorders NEC",
                "hlgt_code": "10038385", "hlgt_name": "Renal disorders (excl nephropathies)",
                "soc_code": "10038359", "soc_name": "Renal and urinary disorders",
                "synonyms": ["kidney toxicity", "kidney damage", "renal toxicity", "kidney problem", "kidney not working"]
            },
        ]
        logger.info(f"Loaded {len(self.meddra_terms)} expanded demo MedDRA terms")
    
    def _load_transformer_model(self) -> None:
        """Load the transformer model and tokenizer."""
        model_path = self.get_model_path()
        logger.info(f"Loading transformer model: {model_path}")
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_path,
                clean_up_tokenization_spaces=False
            )
            self.model = AutoModel.from_pretrained(model_path)
            self.model.to(self.device)
            self.model.eval()
            
            logger.info(f"Model loaded on {self.device}")
            
        except Exception as e:
            logger.warning(f"Failed to load {model_path}, falling back to MiniLM: {e}")
            # Fallback to a lightweight model
            fallback_model = "sentence-transformers/all-MiniLM-L6-v2"
            self.tokenizer = AutoTokenizer.from_pretrained(fallback_model)
            self.model = AutoModel.from_pretrained(fallback_model)
            self.model.to(self.device)
            self.model.eval()
    
    def _mean_pooling(
        self,
        model_output: torch.Tensor,
        attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """Apply mean pooling to get sentence embeddings."""
        token_embeddings = model_output.last_hidden_state
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(
            token_embeddings.size()
        ).float()
        
        sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, dim=1)
        sum_mask = torch.clamp(input_mask_expanded.sum(dim=1), min=1e-9)
        
        return sum_embeddings / sum_mask
    
    def _get_embedding(self, texts: List[str]) -> np.ndarray:
        """
        Get embeddings for a list of texts.
        
        Args:
            texts: List of text strings
            
        Returns:
            Numpy array of embeddings
        """
        if not texts:
            return np.array([])
        
        # Tokenize
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors='pt'
        )
        
        # Move to device
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        
        # Get embeddings
        with torch.no_grad():
            outputs = self.model(**encoded)
            embeddings = self._mean_pooling(outputs, encoded['attention_mask'])
            
            # Normalize embeddings
            embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
        
        return embeddings.cpu().numpy()
    
    def _compute_term_embeddings(self) -> None:
        """Pre-compute embeddings for all MedDRA terms."""
        logger.info("Computing MedDRA term embeddings...")
        
        # Create text representations for each term
        term_texts = []
        for term in self.meddra_terms:
            # Combine LLT name with synonyms for richer representation
            text_parts = [term['llt_name']]
            if 'synonyms' in term and term['synonyms']:
                text_parts.extend(term['synonyms'][:5])  # Include more synonyms
            term_texts.append(' '.join(text_parts))
        
        # Batch compute embeddings
        batch_size = 32
        all_embeddings = []
        
        for i in range(0, len(term_texts), batch_size):
            batch = term_texts[i:i + batch_size]
            embeddings = self._get_embedding(batch)
            all_embeddings.append(embeddings)
        
        self.term_embeddings = np.vstack(all_embeddings)
        logger.info(f"Computed embeddings for {len(self.meddra_terms)} terms")
    
    def _cosine_similarity(
        self,
        query_embedding: np.ndarray,
        term_embeddings: np.ndarray
    ) -> np.ndarray:
        """Compute cosine similarity between query and all terms."""
        # Since embeddings are normalized, cosine similarity is just dot product
        return np.dot(term_embeddings, query_embedding.T).flatten()
    
    def _compute_hybrid_scores(
        self,
        query: str,
        similarities: np.ndarray
    ) -> np.ndarray:
        """
        Compute hybrid scores combining embedding similarity with keyword matching.
        
        Uses preprocessed text to handle layman language, misspellings, and
        poor English. Includes fuzzy matching for near-miss words.
        """
        # Preprocess the query to normalize and expand with medical context
        enriched_query = preprocess_clinical_text(query)
        query_lower = enriched_query.lower()
        query_words = set(query_lower.split())
        
        # Remove common stop words
        stop_words = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'of', 'and', 
                      'or', 'with', 'has', 'have', 'had', 'to', 'for', 'in', 'on',
                      'patient', 'complains', 'reports', 'presents', 'experiencing',
                      'i', 'am', 'my', 'me', 'he', 'she', 'they', 'it', 'we',
                      'do', 'not', 'very', 'much', 'lot', 'also', 'been', 'being',
                      'from', 'since', 'last', 'days', 'weeks', 'months', 'years'}
        query_words = query_words - stop_words
        
        hybrid_scores = np.zeros(len(self.meddra_terms))
        
        # Normalize embedding similarities
        min_sim = np.min(similarities)
        max_sim = np.max(similarities)
        if max_sim - min_sim > 0.001:
            norm_sims = (similarities - min_sim) / (max_sim - min_sim)
        else:
            norm_sims = np.zeros_like(similarities)
        
        for i, term in enumerate(self.meddra_terms):
            term_name = term['llt_name'].lower()
            term_words = set(term_name.split())
            synonyms = [s.lower() for s in term.get('synonyms', [])]
            
            # Keyword matching score
            keyword_score = 0.0
            
            # Check for exact term name in query
            if term_name in query_lower:
                keyword_score = 1.0  # Perfect match
            else:
                # Check word overlap
                overlap = query_words & term_words
                if overlap:
                    overlap_ratio = len(overlap) / len(term_words)
                    keyword_score = max(keyword_score, overlap_ratio * 0.9)
                
                # Check if any query word is in term name or vice versa
                for qw in query_words:
                    if len(qw) < 3:
                        continue
                    if qw in term_name:
                        keyword_score = max(keyword_score, 0.85)
                    elif term_name in qw:
                        keyword_score = max(keyword_score, 0.8)
                    # Fuzzy match for typo tolerance
                    for tw in term_words:
                        if len(tw) >= 4:
                            fs = fuzzy_match_score(qw, tw, threshold=0.78)
                            if fs > 0:
                                keyword_score = max(keyword_score, fs * 0.75)
                
                # Check synonyms (including layman terms)
                for syn in synonyms:
                    if syn in query_lower:
                        keyword_score = max(keyword_score, 0.95)
                        break
                    syn_words = set(syn.split())
                    syn_overlap = query_words & syn_words
                    if syn_overlap:
                        syn_ratio = len(syn_overlap) / len(syn_words) if syn_words else 0
                        keyword_score = max(keyword_score, 0.7 * syn_ratio + 0.2)
                    # Fuzzy match synonyms
                    for sw in syn_words:
                        if len(sw) >= 4:
                            for qw in query_words:
                                if len(qw) >= 3:
                                    fs = fuzzy_match_score(qw, sw, threshold=0.78)
                                    if fs > 0:
                                        keyword_score = max(keyword_score, fs * 0.65)
            
            # Combine: heavily weight keyword matches when they exist
            if keyword_score > 0.5:
                hybrid_scores[i] = 0.3 * norm_sims[i] + 0.7 * keyword_score
            elif keyword_score > 0:
                hybrid_scores[i] = 0.5 * norm_sims[i] + 0.5 * keyword_score
            else:
                hybrid_scores[i] = 0.6 * norm_sims[i]
        
        return hybrid_scores
    
    def predict(
        self,
        patient_condition: str,
        top_k: int = 5,
        threshold: float = 0.3,
        include_hierarchy: bool = True,
        include_synonyms: bool = False
    ) -> Dict[str, Any]:
        """
        Predict MedDRA terms for a patient condition.
        
        Args:
            patient_condition: Description of patient condition
            top_k: Number of top predictions to return
            threshold: Minimum similarity threshold
            include_hierarchy: Include full MedDRA hierarchy
            include_synonyms: Include term synonyms
            
        Returns:
            Dictionary with predictions and metadata
        """
        if not self._is_loaded:
            raise RuntimeError("MedDRA predictor not loaded. Call load() first.")
        
        start_time = time.time()
        
        # Preprocess input: normalize spelling, expand layman language
        preprocessed_condition = preprocess_clinical_text(patient_condition)
        
        # Get query embedding using preprocessed text for better semantic match
        query_embedding = self._get_embedding([preprocessed_condition])
        
        # Compute raw cosine similarities
        similarities = self._cosine_similarity(query_embedding, self.term_embeddings)
        
        # Compute hybrid scores combining embedding similarity with keyword matching
        # Uses preprocessed text internally for layman/misspelling handling
        hybrid_scores = self._compute_hybrid_scores(patient_condition, similarities)
        
        # Get top-k indices based on hybrid scores
        top_indices = np.argsort(hybrid_scores)[::-1][:top_k * 2]
        
        # Build predictions
        predictions = []
        seen_pt_codes = set()  # Avoid duplicate preferred terms
        
        for idx in top_indices:
            if len(predictions) >= top_k:
                break
            
            raw_similarity = float(similarities[idx])
            hybrid_score = float(hybrid_scores[idx])
            
            if hybrid_score < threshold:
                continue
            
            term = self.meddra_terms[idx]
            pt_code = term.get('pt_code', term['llt_code'])
            
            # Skip if we already have this preferred term
            if pt_code in seen_pt_codes:
                continue
            seen_pt_codes.add(pt_code)
            
            # Calculate confidence based on:
            # 1. Hybrid score (combined embedding + keyword)
            # 2. Term specificity (penalize very generic terms)
            # 3. Query-term word overlap (exact match bonus)
            confidence = self._calculate_confidence(
                patient_condition, term, raw_similarity, hybrid_score
            )
            
            prediction = {
                'llt_code': term['llt_code'],
                'llt_name': term['llt_name'],
                'confidence': round(confidence, 4),
                'semantic_similarity': round(hybrid_score, 4),
                'raw_similarity': round(raw_similarity, 4),
                'matched_text': patient_condition[:100]
            }
            
            if include_hierarchy:
                prediction['hierarchy'] = {
                    'soc_code': term.get('soc_code', ''),
                    'soc_name': term.get('soc_name', ''),
                    'hlgt_code': term.get('hlgt_code', ''),
                    'hlgt_name': term.get('hlgt_name', ''),
                    'hlt_code': term.get('hlt_code', ''),
                    'hlt_name': term.get('hlt_name', ''),
                    'pt_code': term.get('pt_code', ''),
                    'pt_name': term.get('pt_name', '')
                }
            
            if include_synonyms and 'synonyms' in term:
                prediction['synonyms'] = term['synonyms']
            
            predictions.append(prediction)
        
        processing_time = (time.time() - start_time) * 1000
        
        return {
            'predictions': predictions,
            'processing_time_ms': round(processing_time, 2),
            'model_version': self._model_version,
            'transformer_model': self.get_model_path(),
            'input_text': patient_condition,
            'num_terms_evaluated': len(self.meddra_terms)
        }
    
    def _calibrate_similarities(self, similarities: np.ndarray) -> np.ndarray:
        """
        Calibrate raw cosine similarities to meaningful probability scores.
        
        Biomedical embeddings typically have high baseline similarity (0.3-0.5)
        even for unrelated terms. This calibration rescales to 0-1 range.
        """
        # Use percentile-based calibration for better differentiation
        # This normalizes based on the actual distribution of similarities
        min_sim = np.min(similarities)
        max_sim = np.max(similarities)
        
        # If all similarities are the same, return zeros
        if max_sim - min_sim < 0.001:
            return np.zeros_like(similarities)
        
        # Rescale to 0-1 based on actual min/max in this batch
        calibrated = (similarities - min_sim) / (max_sim - min_sim)
        
        # Apply slight dampening to prevent overconfidence
        # Scores in the middle range get compressed more
        calibrated = calibrated ** 0.8  # Gentle power scaling
        
        return calibrated
    
    def _calculate_confidence(
        self,
        query: str,
        term: Dict,
        raw_similarity: float,
        calibrated_similarity: float
    ) -> float:
        """
        Calculate confidence score with multiple factors.
        
        Factors:
        1. Calibrated semantic similarity (base score)
        2. Word overlap bonus (exact term matches)
        3. Synonym match bonus
        4. Term specificity penalty (generic terms get lower scores)
        """
        # Base score from calibrated similarity (scaled to max 0.6)
        base_score = calibrated_similarity * 0.6
        
        # Normalize query for matching
        query_lower = query.lower()
        query_words = set(query_lower.split())
        
        # Factor 1: Exact term name match bonus
        term_name = term['llt_name'].lower()
        term_words = set(term_name.split())
        
        word_overlap = len(query_words & term_words)
        if word_overlap > 0:
            # Bonus based on how many term words are in query
            overlap_ratio = word_overlap / len(term_words)
            exact_match_bonus = overlap_ratio * 0.25  # Up to 25% bonus
        else:
            exact_match_bonus = 0
        
        # Factor 2: Synonym match bonus
        synonym_bonus = 0
        synonyms = term.get('synonyms', [])
        for syn in synonyms:
            if syn.lower() in query_lower:
                synonym_bonus = 0.15  # 15% bonus for synonym match
                break
        
        # Factor 3: Full phrase match (very high confidence boost)
        if term_name in query_lower:
            exact_match_bonus = 0.35  # Strong boost for exact term match
        
        # Factor 4: Term specificity adjustment
        # Generic terms like "Pain" get slight penalty
        generic_terms = {'pain', 'disorder', 'condition', 'syndrome', 'disease', 
                        'symptom', 'abnormal', 'increased', 'decreased', 'unspecified'}
        if term_words & generic_terms and word_overlap == 0:
            specificity_penalty = 0.1
        else:
            specificity_penalty = 0
        
        # Calculate final confidence
        confidence = base_score + exact_match_bonus + synonym_bonus - specificity_penalty
        
        # Ensure confidence is in valid range
        confidence = min(0.95, max(0.05, confidence))
        
        return confidence
    
    def batch_predict(
        self,
        conditions: List[str],
        top_k: int = 5,
        threshold: float = 0.3,
        include_hierarchy: bool = True
    ) -> Dict[str, Any]:
        """
        Batch predict MedDRA terms for multiple conditions.
        
        Args:
            conditions: List of condition descriptions
            top_k: Number of top predictions per condition
            threshold: Minimum similarity threshold
            include_hierarchy: Include full MedDRA hierarchy
            
        Returns:
            Dictionary with batch results
        """
        start_time = time.time()
        
        results = []
        for condition in conditions:
            result = self.predict(
                patient_condition=condition,
                top_k=top_k,
                threshold=threshold,
                include_hierarchy=include_hierarchy
            )
            results.append(result)
        
        total_time = (time.time() - start_time) * 1000
        
        return {
            'results': results,
            'total_processing_time_ms': round(total_time, 2),
            'batch_size': len(conditions)
        }
    
    def search_by_code(self, code: str) -> Optional[Dict]:
        """
        Search for a MedDRA term by code.
        
        Args:
            code: LLT, PT, HLT, HLGT, or SOC code
            
        Returns:
            Term dictionary if found, None otherwise
        """
        code = code.strip()
        
        for term in self.meddra_terms:
            if (term.get('llt_code') == code or
                term.get('pt_code') == code or
                term.get('hlt_code') == code or
                term.get('hlgt_code') == code or
                term.get('soc_code') == code):
                return term
        
        return None
    
    def get_hierarchy(self, pt_code: str) -> Optional[Dict]:
        """
        Get the full hierarchy for a preferred term.
        
        Args:
            pt_code: Preferred term code
            
        Returns:
            Hierarchy dictionary if found
        """
        term = self.search_by_code(pt_code)
        if not term:
            return None
        
        return {
            'llt': {'code': term['llt_code'], 'name': term['llt_name']},
            'pt': {'code': term.get('pt_code', ''), 'name': term.get('pt_name', '')},
            'hlt': {'code': term.get('hlt_code', ''), 'name': term.get('hlt_name', '')},
            'hlgt': {'code': term.get('hlgt_code', ''), 'name': term.get('hlgt_name', '')},
            'soc': {'code': term.get('soc_code', ''), 'name': term.get('soc_name', '')}
        }


# Global singleton instance
meddra_predictor = MedDRATermPredictor()
