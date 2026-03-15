"""
Clinical Text Preprocessor.

Normalizes patient descriptions written in layman language, broken English,
or with common misspellings into forms that medical keyword matching can handle.
"""
import re
from typing import List, Set


# Common medical misspellings → correct forms
MEDICAL_MISSPELLINGS = {
    # Heart-related
    "hart": "heart", "hert": "heart", "haert": "heart",
    "attck": "attack", "atack": "attack", "attak": "attack",
    "cheast": "chest", "chesst": "chest",
    "palpatations": "palpitations", "palpatition": "palpitations",
    "palpation": "palpitations",
    "bloodpressure": "blood pressure",
    "hipertension": "hypertension", "hypertention": "hypertension",
    "hypertenshion": "hypertension",
    "colesterol": "cholesterol", "cholestrol": "cholesterol",
    "cholesteral": "cholesterol",
    # Respiratory
    "asthama": "asthma", "asthama": "asthma", "astma": "asthma",
    "numonia": "pneumonia", "pnuemonia": "pneumonia",
    "pnemonia": "pneumonia", "pneumonia": "pneumonia",
    "brething": "breathing", "breathin": "breathing",
    "breating": "breathing", "breathng": "breathing",
    "couf": "cough", "cof": "cough", "koff": "cough",
    "coughing": "cough",
    # Diabetes
    "diabetis": "diabetes", "diabeties": "diabetes",
    "diabeetes": "diabetes", "diebetes": "diabetes",
    "diabtes": "diabetes", "diabitis": "diabetes",
    "suger": "sugar", "shugar": "sugar",
    # GI
    "diarhea": "diarrhea", "diarreha": "diarrhea",
    "diarea": "diarrhea", "diarrhoea": "diarrhea",
    "diarrea": "diarrhea", "diareha": "diarrhea",
    "stomac": "stomach", "stomack": "stomach", "stumach": "stomach",
    "vomiting": "vomiting", "vomitting": "vomiting",
    "vommiting": "vomiting", "vomting": "vomiting",
    "nausia": "nausea", "nausea": "nausea", "nosia": "nausea",
    "acidity": "acid reflux", "acidty": "acid reflux",
    "constipaton": "constipation", "constpation": "constipation",
    # Pain
    "headach": "headache", "headake": "headache", "hedache": "headache",
    "headaces": "headache", "hed ache": "headache",
    "migrane": "migraine", "migrene": "migraine",
    "backpain": "back pain", "bak pain": "back pain",
    "neckpain": "neck pain", "nek pain": "neck pain",
    "stomachache": "stomach pain", "stomachpain": "stomach pain",
    "bellyache": "belly pain", "tummyache": "stomach pain",
    # General
    "feaver": "fever", "faver": "fever", "fevr": "fever",
    "feber": "fever",
    "infecshun": "infection", "infecton": "infection",
    "infction": "infection",
    "sweling": "swelling", "sweling": "swelling",
    "alergy": "allergy", "alurgy": "allergy", "allergi": "allergy",
    "tierd": "tired", "tird": "tired", "tyred": "tired",
    "fatique": "fatigue", "fatque": "fatigue",
    "dizzy": "dizziness", "dizy": "dizziness",
    "itching": "itching", "iching": "itching",
    "anxious": "anxiety", "anxius": "anxiety",
    "depresion": "depression", "depressd": "depression",
    "deppression": "depression",
    "insomina": "insomnia", "insomnia": "insomnia",
    "canser": "cancer", "cancr": "cancer",
    # Renal/Urinary
    "kidny": "kidney", "kideny": "kidney",
    "urin": "urinary", "urinery": "urinary",
    "pee": "urinary",
    # Neuro
    "siezure": "seizure", "seziure": "seizure",
    "numbnes": "numbness", "numbnes": "numbness",
    "stroak": "stroke", "strok": "stroke",
    "paralisis": "paralysis", "paralsis": "paralysis",
    # Musculoskeletal
    "artheritis": "arthritis", "arthitis": "arthritis",
    "artritis": "arthritis",
    "fractur": "fracture", "frakture": "fracture",
    "swolen": "swollen", "swoolen": "swollen",
}

# Layman phrases → medical concepts
# Maps everyday language to medical terminology that keyword matching can find
LAYMAN_TO_MEDICAL = {
    # Heart/Cardiovascular
    "heart pumping fast": "tachycardia rapid heart rate palpitations",
    "heart beating fast": "tachycardia rapid heart rate palpitations",
    "heart racing": "tachycardia rapid heart rate palpitations",
    "heart is racing": "tachycardia rapid heart rate palpitations",
    "heart beating slow": "bradycardia slow heart rate",
    "heart skipping": "arrhythmia irregular heartbeat atrial fibrillation",
    "heart skipping beats": "arrhythmia irregular heartbeat atrial fibrillation",
    "chest tightness": "chest pain angina coronary artery disease",
    "chest hurts": "chest pain angina",
    "chest is paining": "chest pain angina",
    "heart paining": "chest pain heart attack myocardial infarction",
    "heart is weak": "heart failure congestive heart cardiac failure",
    "bp high": "hypertension high blood pressure",
    "bp low": "hypotension low blood pressure",
    "pressure high": "hypertension high blood pressure elevated bp",
    "pressure low": "hypotension low blood pressure",
    "blood pressure up": "hypertension high blood pressure",
    "blood pressure down": "hypotension low blood pressure",
    "legs swelling": "peripheral edema swelling legs heart failure",
    "feet swelling": "peripheral edema swelling legs heart failure",
    "ankles swollen": "peripheral edema ankle swelling heart failure",
    "clot in leg": "deep vein thrombosis dvt leg clot",
    "clot in lung": "pulmonary embolism pe lung clot",
    "blood clot": "thrombosis embolism dvt",

    # Respiratory
    "cant breathe": "shortness of breath dyspnea difficulty breathing respiratory failure",
    "can not breathe": "shortness of breath dyspnea difficulty breathing",
    "cannot breathe": "shortness of breath dyspnea difficulty breathing",
    "hard to breathe": "shortness of breath dyspnea difficulty breathing",
    "breathing problem": "shortness of breath dyspnea difficulty breathing",
    "breathing difficulty": "shortness of breath dyspnea difficulty breathing",
    "breathing trouble": "shortness of breath dyspnea difficulty breathing",
    "out of breath": "shortness of breath dyspnea sob",
    "gasping": "shortness of breath dyspnea respiratory failure",
    "wheezing sound": "wheezing asthma bronchospasm",
    "whistling when breathing": "wheezing asthma bronchospasm",
    "lung problem": "copd pneumonia respiratory",
    "lung infection": "pneumonia respiratory infection",
    "cold and cough": "upper respiratory infection cold cough",
    "sore throat": "pharyngitis sore throat upper respiratory infection",
    "throat pain": "pharyngitis sore throat",
    "throat hurts": "pharyngitis sore throat",
    "blocked nose": "nasal congestion upper respiratory infection",
    "nose blocked": "nasal congestion upper respiratory infection",
    "running nose": "rhinorrhea nasal discharge upper respiratory infection",

    # Diabetes/Metabolic
    "sugar high": "hyperglycemia diabetes high blood sugar elevated glucose",
    "sugar low": "hypoglycemia low blood sugar",
    "sugar problem": "diabetes mellitus diabetic",
    "sugar level high": "hyperglycemia diabetes high blood sugar",
    "sugar level low": "hypoglycemia low blood sugar",
    "blood sugar up": "hyperglycemia diabetes high blood sugar",
    "blood sugar high": "hyperglycemia diabetes high blood sugar",
    "blood sugar low": "hypoglycemia low blood sugar",
    "too much sugar": "hyperglycemia diabetes high blood sugar",
    "frequent urination": "diabetes polyuria frequent urination",
    "peeing a lot": "diabetes polyuria frequent urination",
    "always thirsty": "diabetes polydipsia excessive thirst",
    "drinking lots of water": "diabetes polydipsia excessive thirst",
    "weight gain": "obesity overweight bmi elevated",
    "getting fat": "obesity overweight bmi elevated",
    "too heavy": "obesity overweight bmi elevated",
    "thyroid problem": "hypothyroidism hyperthyroidism thyroid",
    "thyroid high": "hyperthyroidism thyrotoxicosis overactive thyroid",
    "thyroid low": "hypothyroidism low thyroid underactive thyroid",
    "fat in blood": "hyperlipidemia high cholesterol dyslipidemia",
    "cholesterol high": "hyperlipidemia high cholesterol elevated lipids",
    "cholesterol problem": "hyperlipidemia high cholesterol dyslipidemia",

    # Pain
    "body pain": "myalgia body ache generalized pain",
    "body ache": "myalgia body ache generalized pain",
    "body hurting": "myalgia body ache generalized pain",
    "full body pain": "myalgia body ache generalized pain",
    "head hurts": "headache cephalgia head pain",
    "head paining": "headache cephalgia head pain",
    "head is heavy": "headache cephalgia head pain",
    "back hurts": "back pain lower back pain lumbago lumbar pain",
    "back paining": "back pain lower back pain lumbago",
    "back is hurting": "back pain lower back pain lumbago",
    "lower back problem": "low back pain lumbago lumbar pain",
    "neck hurts": "neck pain cervical pain cervicalgia",
    "neck stiff": "neck pain cervical pain stiff neck",
    "neck paining": "neck pain cervical pain cervicalgia",
    "knee hurts": "knee pain knee osteoarthritis",
    "knee paining": "knee pain knee osteoarthritis",
    "knee problem": "knee pain knee osteoarthritis knee arthritis",
    "joint pain": "arthralgia joint pain joint ache",
    "joints hurting": "arthralgia joint pain joint ache",
    "joints swollen": "arthritis joint swelling inflammatory arthritis",
    "muscle pain": "myalgia muscle pain muscle ache",
    "muscles hurting": "myalgia muscle pain muscle ache",
    "stomach hurts": "abdominal pain stomach pain gastritis",
    "stomach paining": "abdominal pain stomach pain gastritis",
    "tummy hurts": "abdominal pain stomach pain",
    "tummy pain": "abdominal pain stomach pain",
    "belly hurts": "abdominal pain belly pain stomach pain",
    "belly paining": "abdominal pain belly pain stomach pain",

    # GI/Digestive
    "throwing up": "vomiting emesis nausea",
    "feeling sick": "nausea feeling sick queasy",
    "want to vomit": "nausea feeling sick queasy",
    "feel like vomiting": "nausea feeling sick queasy",
    "loose motions": "diarrhea loose stools watery stools",
    "loose stools": "diarrhea loose stools watery stools",
    "watery stools": "diarrhea loose stools watery stools",
    "running stomach": "diarrhea loose stools",
    "stomach upset": "gastritis nausea abdominal pain dyspepsia",
    "indigestion": "gastritis dyspepsia acid reflux",
    "gas problem": "gastritis dyspepsia bloating flatulence",
    "bloating": "gastritis dyspepsia bloating abdominal distension",
    "burning in stomach": "gastritis acid reflux gerd heartburn",
    "burning in chest": "heartburn acid reflux gerd esophagitis",
    "acid in stomach": "acid reflux gerd heartburn",
    "food not digesting": "dyspepsia indigestion gastritis",
    "not able to eat": "anorexia loss of appetite dysphagia",
    "no appetite": "anorexia loss of appetite",
    "difficulty swallowing": "dysphagia difficulty swallowing",
    "hard to swallow": "dysphagia difficulty swallowing",
    "blood in stool": "gastrointestinal bleeding rectal bleeding hematochezia",
    "passing blood": "gastrointestinal bleeding rectal bleeding",
    "gallbladder problem": "gallstones cholelithiasis gallbladder",

    # Neurological
    "feeling dizzy": "dizziness vertigo lightheadedness giddiness",
    "head spinning": "dizziness vertigo lightheadedness",
    "room spinning": "dizziness vertigo",
    "losing balance": "dizziness vertigo ataxia",
    "fainting": "syncope fainting loss of consciousness",
    "blacking out": "syncope fainting loss of consciousness",
    "hands shaking": "tremor shaking hands",
    "body shaking": "tremor seizure shaking",
    "fits": "seizure epilepsy convulsion",
    "falling down suddenly": "seizure syncope fainting",
    "loss of feeling": "numbness paresthesia neuropathy",
    "tingling hands": "numbness paresthesia tingling neuropathy",
    "tingling feet": "numbness paresthesia tingling neuropathy",
    "pins and needles": "numbness paresthesia tingling",
    "cant feel legs": "numbness paralysis neuropathy",
    "cant move": "paralysis weakness motor deficit",
    "face drooping": "stroke cva facial droop cerebral infarction",
    "one side weak": "stroke cva hemiparesis cerebral infarction",
    "speech problem": "stroke dysarthria cva aphasia",
    "cant speak properly": "stroke dysarthria aphasia speech difficulty",
    "memory problem": "cognitive impairment dementia memory loss",
    "forgetting things": "cognitive impairment dementia memory loss",

    # Mental health
    "feeling sad": "depression depressed low mood sadness",
    "feeling low": "depression depressed low mood",
    "dont want to do anything": "depression depressed apathy",
    "no interest": "depression anhedonia loss of interest",
    "feeling hopeless": "depression depressed hopelessness",
    "want to die": "suicidal ideation depression self harm",
    "feeling worried": "anxiety anxious worried nervousness",
    "feeling scared": "anxiety anxious fear panic",
    "panic feeling": "anxiety panic attack panic disorder",
    "heart racing scared": "panic attack anxiety tachycardia",
    "cant sleep": "insomnia sleeplessness difficulty sleeping",
    "not sleeping": "insomnia sleeplessness difficulty sleeping",
    "sleeping too much": "hypersomnia excessive sleepiness",
    "drinking too much alcohol": "alcohol dependence alcoholism",
    "smoking a lot": "smoking smoker nicotine tobacco",

    # Kidney/Urinary
    "kidney problem": "kidney disease chronic kidney renal insufficiency",
    "kidney pain": "kidney disease renal pain flank pain",
    "kidney not working": "kidney failure renal failure esrd dialysis",
    "burning when urinating": "urinary tract infection uti dysuria bladder infection",
    "pain when peeing": "urinary tract infection uti dysuria",
    "blood in urine": "hematuria urinary tract infection kidney disease",
    "peeing blood": "hematuria urinary tract infection",
    "cant pee": "urinary retention urinary obstruction",
    "leaking urine": "urinary incontinence",

    # Skin
    "skin rash": "rash dermatitis skin eruption",
    "red patches": "rash dermatitis erythema skin inflammation",
    "skin itching": "pruritus itching itchy skin",
    "body itching": "pruritus itching itchy skin urticaria",
    "skin bumps": "urticaria hives rash skin eruption",
    "skin problem": "dermatitis eczema skin rash skin inflammation",
    "skin burning": "dermatitis skin inflammation burning sensation",
    "skin peeling": "dermatitis exfoliative skin disorder",
    "wounds not healing": "ulcer chronic wound impaired healing",

    # General/Constitutional
    "always tired": "fatigue tiredness exhaustion lethargy",
    "no energy": "fatigue tiredness exhaustion lethargy",
    "feeling weak": "weakness fatigue asthenia",
    "body weak": "weakness fatigue asthenia",
    "feeling hot": "fever febrile elevated temperature pyrexia",
    "body hot": "fever febrile elevated temperature pyrexia",
    "body is hot": "fever febrile elevated temperature pyrexia",
    "high temperature": "fever febrile elevated temperature pyrexia",
    "chills": "fever chills rigors",
    "shivering": "fever chills rigors",
    "losing weight": "weight loss unexplained weight loss",
    "lost weight suddenly": "weight loss unexplained weight loss",
    "night sweats": "night sweats fever infection",
    "sweating a lot": "diaphoresis excessive sweating hyperhidrosis",
    "vision blurry": "blurred vision visual disturbance",
    "cant see properly": "blurred vision visual disturbance vision loss",
    "eyes red": "conjunctivitis eye inflammation red eye",
    "eyes hurting": "eye pain ophthalmalgia",
    "ear pain": "otalgia ear pain ear infection",
    "cant hear": "hearing loss deafness",
    "bleeding": "hemorrhage bleeding",
    "bruising easily": "thrombocytopenia low platelets bruising coagulopathy",

    # Infectious
    "infection": "infection sepsis bacteremia",
    "wound infection": "infection wound sepsis",
    "cold symptoms": "upper respiratory infection cold common cold",
    "flu symptoms": "influenza flu viral infection",
    "body is hot and cold": "fever chills infection",

    # Trauma
    "broken bone": "fracture broken bone",
    "fell down": "fall injury fracture",
    "hit my head": "head injury concussion brain injury",
    "accident injury": "injury trauma fracture",
    "twisted ankle": "sprain ankle injury",
    "cut myself": "laceration wound cut",

    # Dehydration/Electrolyte
    "very thirsty": "dehydration fluid loss polydipsia",
    "not drinking water": "dehydration fluid loss",
    "mouth dry": "dehydration dry mouth xerostomia",
    "feeling dry": "dehydration fluid loss",
    "salt low": "hyponatremia low sodium",
    "potassium low": "hypokalemia low potassium",
}

# Common contractions and informal patterns to expand
INFORMAL_EXPANSIONS = {
    "cant": "cannot",
    "dont": "do not",
    "doesnt": "does not",
    "didnt": "did not",
    "wouldnt": "would not",
    "couldnt": "could not",
    "shouldnt": "should not",
    "isnt": "is not",
    "arent": "are not",
    "wasnt": "was not",
    "werent": "were not",
    "havent": "have not",
    "hasnt": "has not",
    "wont": "will not",
    "im": "i am",
    "ive": "i have",
    "hes": "he is",
    "shes": "she is",
    "theyre": "they are",
    "theyve": "they have",
    "weve": "we have",
    "youre": "you are",
    "youve": "you have",
    "thats": "that is",
    "whats": "what is",
    "hows": "how is",
    "theres": "there is",
}


def normalize_text(text: str) -> str:
    """
    Normalize clinical text for better matching.
    
    - Lowercases
    - Removes extra whitespace
    - Expands contractions
    - Fixes common misspellings
    """
    if not text:
        return ""

    # Lowercase
    text = text.lower().strip()

    # Remove special chars but keep apostrophes for contractions, hyphens
    text = re.sub(r"[^\w\s'\-/]", " ", text)

    # Handle contractions with apostrophes first (can't → cant)
    text = text.replace("'", "")

    # Expand informal contractions
    words = text.split()
    expanded = []
    for w in words:
        expanded.append(INFORMAL_EXPANSIONS.get(w, w))
    text = " ".join(expanded)

    # Fix misspellings – replace whole words
    words = text.split()
    corrected = []
    for w in words:
        corrected.append(MEDICAL_MISSPELLINGS.get(w, w))
    text = " ".join(corrected)

    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


def expand_with_medical_context(text: str) -> str:
    """
    Expand the normalized text with medical context from layman phrases.
    
    Scans the text for known layman phrases and appends corresponding
    medical terminology so keyword matching can pick them up.
    """
    text_lower = text.lower()
    expansions: Set[str] = set()

    # Sort by length descending so longer phrases match first
    sorted_phrases = sorted(LAYMAN_TO_MEDICAL.keys(), key=len, reverse=True)

    for phrase in sorted_phrases:
        if phrase in text_lower:
            medical_terms = LAYMAN_TO_MEDICAL[phrase]
            expansions.add(medical_terms)

    if expansions:
        return text + " " + " ".join(expansions)
    return text


def fuzzy_match_score(word: str, target: str, threshold: float = 0.75) -> float:
    """
    Simple character-level similarity between two words.
    Returns a score between 0 and 1. Returns 0 if below threshold.
    Uses a simplified Levenshtein ratio without external dependencies.
    """
    if not word or not target:
        return 0.0
    if word == target:
        return 1.0

    # Quick length check – if too different, skip
    len_diff = abs(len(word) - len(target))
    max_len = max(len(word), len(target))
    if len_diff / max_len > (1 - threshold):
        return 0.0

    # Compute Levenshtein distance
    m, n = len(word), len(target)
    # Use two-row optimization
    prev = list(range(n + 1))
    curr = [0] * (n + 1)

    for i in range(1, m + 1):
        curr[0] = i
        for j in range(1, n + 1):
            cost = 0 if word[i - 1] == target[j - 1] else 1
            curr[j] = min(
                prev[j] + 1,       # deletion
                curr[j - 1] + 1,   # insertion
                prev[j - 1] + cost  # substitution
            )
        prev, curr = curr, prev

    distance = prev[n]
    ratio = 1.0 - (distance / max_len)

    return ratio if ratio >= threshold else 0.0


def preprocess_clinical_text(text: str) -> str:
    """
    Full preprocessing pipeline for patient descriptions.
    
    1. Normalize (lowercase, fix spelling, expand contractions)
    2. Expand with medical context (layman → medical mapping)
    
    Returns the enriched text ready for keyword or semantic matching.
    """
    normalized = normalize_text(text)
    enriched = expand_with_medical_context(normalized)
    return enriched
