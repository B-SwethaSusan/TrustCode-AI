"""
Medical Coding Intelligence Platform - Streamlit Frontend

A comprehensive UI for medical code prediction, validation, and risk analysis.
"""
import os
import json
import hashlib
import secrets
from typing import List, Dict, Optional, Any
from datetime import datetime, timedelta

import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configuration
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")
API_KEY = os.getenv("API_KEY", "mcip-dev-key-2026")

# Common request headers
API_HEADERS = {"X-API-Key": API_KEY}

# Demo users for authentication (in production, use a proper database)
USERS_DB = {
    "admin": {
        "password_hash": hashlib.sha256("admin123".encode()).hexdigest(),
        "name": "Administrator",
        "role": "admin",
        "email": "admin@medicalcoding.com"
    },
    "doctor": {
        "password_hash": hashlib.sha256("doctor123".encode()).hexdigest(),
        "name": "Dr. Smith",
        "role": "physician",
        "email": "doctor@hospital.com"
    },
    "coder": {
        "password_hash": hashlib.sha256("coder123".encode()).hexdigest(),
        "name": "Medical Coder",
        "role": "coder",
        "email": "coder@medicalcoding.com"
    },
    "demo": {
        "password_hash": hashlib.sha256("demo".encode()).hexdigest(),
        "name": "Demo User",
        "role": "viewer",
        "email": "demo@example.com"
    }
}

# Page configuration
st.set_page_config(
    page_title="Medical Coding Intelligence Platform",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS
st.markdown("""
<style>
    /* Main styling */
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        background: linear-gradient(90deg, #1f77b4, #2ca02c);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #666;
        text-align: center;
        margin-bottom: 1rem;
    }
    
    /* Login page styling */
    .login-container {
        max-width: 400px;
        margin: 0 auto;
        padding: 2rem;
        background: white;
        border-radius: 10px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.1);
    }
    .login-header {
        text-align: center;
        margin-bottom: 2rem;
    }
    .login-header h1 {
        color: #1f77b4;
        font-size: 2rem;
        margin-bottom: 0.5rem;
    }
    .login-header p {
        color: #666;
        font-size: 0.9rem;
    }
    
    /* Card styling */
    .metric-card {
        background: linear-gradient(135deg, #f8f9fa, #e9ecef);
        border-radius: 12px;
        padding: 1.25rem;
        margin: 0.5rem 0;
        border-left: 4px solid #1f77b4;
        box-shadow: 0 2px 8px rgba(0,0,0,0.05);
    }
    .code-card {
        background-color: #e8f4ea;
        border-left: 4px solid #28a745;
        padding: 0.75rem;
        margin: 0.5rem 0;
        border-radius: 4px;
    }
    .warning-card {
        background-color: #fff3cd;
        border-left: 4px solid #ffc107;
        padding: 0.75rem;
        margin: 0.5rem 0;
        border-radius: 4px;
    }
    .error-card {
        background-color: #f8d7da;
        border-left: 4px solid #dc3545;
        padding: 0.75rem;
        margin: 0.5rem 0;
        border-radius: 4px;
    }
    
    /* Feature cards */
    .feature-card {
        background: white;
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
        box-shadow: 0 2px 10px rgba(0,0,0,0.08);
        transition: transform 0.2s, box-shadow 0.2s;
        height: 100%;
    }
    .feature-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 4px 20px rgba(0,0,0,0.12);
    }
    .feature-icon {
        font-size: 3rem;
        margin-bottom: 1rem;
    }
    .feature-title {
        font-size: 1.2rem;
        font-weight: bold;
        color: #333;
        margin-bottom: 0.5rem;
    }
    .feature-desc {
        font-size: 0.9rem;
        color: #666;
    }
    
    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        padding: 0 24px;
        border-radius: 8px;
        font-weight: 500;
    }
    .stTabs [aria-selected="true"] {
        background-color: #1f77b4 !important;
        color: white !important;
    }
    
    /* Risk colors */
    .risk-low { color: #28a745; font-weight: bold; }
    .risk-medium { color: #ffc107; font-weight: bold; }
    .risk-high { color: #fd7e14; font-weight: bold; }
    .risk-critical { color: #dc3545; font-weight: bold; }
    
    /* User info badge */
    .user-badge {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background: #f0f2f6;
        padding: 8px 16px;
        border-radius: 20px;
        font-size: 0.9rem;
    }
    .user-avatar {
        width: 32px;
        height: 32px;
        border-radius: 50%;
        background: linear-gradient(135deg, #1f77b4, #2ca02c);
        display: flex;
        align-items: center;
        justify-content: center;
        color: white;
        font-weight: bold;
    }
    
    /* Quick action buttons */
    .quick-actions {
        display: flex;
        gap: 8px;
        flex-wrap: wrap;
        margin: 1rem 0;
    }
    .quick-action-btn {
        padding: 8px 16px;
        border-radius: 20px;
        border: 1px solid #ddd;
        background: white;
        cursor: pointer;
        transition: all 0.2s;
    }
    .quick-action-btn:hover {
        background: #1f77b4;
        color: white;
        border-color: #1f77b4;
    }
    
    /* Stats row */
    .stats-row {
        display: flex;
        gap: 1rem;
        margin: 1rem 0;
    }
    .stat-item {
        flex: 1;
        background: white;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.05);
    }
    .stat-value {
        font-size: 1.8rem;
        font-weight: bold;
        color: #1f77b4;
    }
    .stat-label {
        font-size: 0.85rem;
        color: #666;
    }
    
    /* Hide streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    .highlight {
        background-color: #ffff00;
        padding: 0 2px;
    }
    .stProgress > div > div > div > div {
        background-color: #1f77b4;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================================
# Authentication Functions
# ============================================================================

def init_session_state():
    """Initialize session state variables."""
    if "authenticated" not in st.session_state:
        st.session_state.authenticated = False
    if "user" not in st.session_state:
        st.session_state.user = None
    if "login_attempts" not in st.session_state:
        st.session_state.login_attempts = 0
    if "session_start" not in st.session_state:
        st.session_state.session_start = None


def hash_password(password: str) -> str:
    """Hash a password using SHA-256."""
    return hashlib.sha256(password.encode()).hexdigest()


def authenticate(username: str, password: str) -> tuple[bool, Optional[Dict]]:
    """Authenticate a user."""
    if username in USERS_DB:
        user = USERS_DB[username]
        if user["password_hash"] == hash_password(password):
            return True, {
                "username": username,
                "name": user["name"],
                "role": user["role"],
                "email": user["email"]
            }
    return False, None


def logout():
    """Log out the current user."""
    st.session_state.authenticated = False
    st.session_state.user = None
    st.session_state.session_start = None
    st.rerun()


def render_login_page():
    """Render the login page."""
    # Center the login form
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        st.markdown("")
        
        # Colorful Logo and header
        st.markdown("""
        <div style="text-align: center; margin-bottom: 2rem;">
            <div style="
                width: 100px; height: 100px;
                margin: 0 auto 1.5rem auto;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
                border-radius: 25px;
                display: flex; align-items: center; justify-content: center;
                box-shadow: 0 10px 30px rgba(102, 126, 234, 0.4);
                font-size: 3rem;
            ">
                🏥
            </div>
            <h1 style="
                background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f5576c 100%);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                background-clip: text;
                font-size: 2.2rem;
                font-weight: 700;
                margin-bottom: 0.5rem;
            ">Medical Coding Platform</h1>
            <p style="color: #666; font-size: 1rem;">AI-Powered ICD-10 & MedDRA Intelligence</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Login form
        with st.form("login_form", clear_on_submit=False):
            st.markdown("### Sign In")
            
            username = st.text_input(
                "Username",
                placeholder="Enter your username",
                key="login_username"
            )
            
            password = st.text_input(
                "Password",
                type="password",
                placeholder="Enter your password",
                key="login_password"
            )
            
            col_remember, col_forgot = st.columns(2)
            with col_remember:
                remember_me = st.checkbox("Remember me", value=True)
            with col_forgot:
                st.markdown("<div style='text-align: right; padding-top: 5px;'><a href='#' style='color: #1f77b4; text-decoration: none;'>Forgot password?</a></div>", unsafe_allow_html=True)
            
            submitted = st.form_submit_button("Sign In", use_container_width=True, type="primary")
            
            if submitted:
                if st.session_state.login_attempts >= 5:
                    st.error("Too many failed attempts. Please try again later.")
                elif username and password:
                    success, user = authenticate(username, password)
                    if success:
                        st.session_state.authenticated = True
                        st.session_state.user = user
                        st.session_state.session_start = datetime.now()
                        st.session_state.login_attempts = 0
                        st.rerun()
                    else:
                        st.session_state.login_attempts += 1
                        st.error("Invalid username or password")
                else:
                    st.warning("Please enter both username and password")
        
        # Demo credentials info
        st.markdown("---")
        with st.expander("Demo Credentials", expanded=False):
            st.markdown("""
            | Username | Password | Role |
            |----------|----------|------|
            | `admin` | `admin123` | Administrator |
            | `doctor` | `doctor123` | Physician |
            | `coder` | `coder123` | Medical Coder |
            | `demo` | `demo` | Viewer |
            """)
        
        # Footer
        st.markdown("""
        <div style="text-align: center; margin-top: 2rem; color: #999; font-size: 0.85rem;">
            <p>Secure login powered by SHA-256 encryption</p>
            <p>© 2026 Medical Coding Intelligence Platform</p>
        </div>
        """, unsafe_allow_html=True)


# ============================================================================
# API Client Functions
# ============================================================================

def check_backend_health() -> Dict[str, Any]:
    """Check if backend is healthy."""
    try:
        response = requests.get(f"{BACKEND_URL}/health", timeout=5, headers=API_HEADERS)
        return response.json()
    except Exception as e:
        return {"status": "error", "message": str(e)}


def predict_codes(
    clinical_text: str,
    top_k: int = 10,
    threshold: float = 0.3,
    include_attention: bool = True
) -> Dict[str, Any]:
    """Call the prediction API."""
    try:
        response = requests.post(
            f"{BACKEND_URL}/predict-codes",
            json={
                "clinical_text": clinical_text,
                "top_k": top_k,
                "threshold": threshold,
                "include_attention": include_attention
            },
            timeout=30,
            headers=API_HEADERS
        )
        return response.json()
    except Exception as e:
        return {"error": str(e)}


def validate_codes(
    icd_codes: List[str],
    cpt_codes: Optional[List[str]] = None,
    patient_age: Optional[int] = None,
    patient_gender: Optional[str] = None
) -> Dict[str, Any]:
    """Call the validation API."""
    try:
        payload = {"icd_codes": icd_codes}
        if cpt_codes:
            payload["cpt_codes"] = cpt_codes
        if patient_age is not None:
            payload["patient_age"] = patient_age
        if patient_gender:
            payload["patient_gender"] = patient_gender
        
        response = requests.post(
            f"{BACKEND_URL}/validate-codes",
            json=payload,
            timeout=10,
            headers=API_HEADERS
        )
        return response.json()
    except Exception as e:
        return {"error": str(e)}


def analyze_audit_risk(
    icd_codes: List[str],
    cpt_codes: Optional[List[str]] = None,
    claim_amount: Optional[float] = None,
    provider_specialty: Optional[str] = None,
    patient_age: Optional[int] = None,
    length_of_stay: Optional[int] = None
) -> Dict[str, Any]:
    """Call the audit risk API."""
    try:
        payload = {"icd_codes": icd_codes}
        if cpt_codes:
            payload["cpt_codes"] = cpt_codes
        if claim_amount is not None:
            payload["claim_amount"] = claim_amount
        if provider_specialty:
            payload["provider_specialty"] = provider_specialty
        if patient_age is not None:
            payload["patient_age"] = patient_age
        if length_of_stay is not None:
            payload["length_of_stay"] = length_of_stay
        
        response = requests.post(
            f"{BACKEND_URL}/audit-risk",
            json=payload,
            timeout=10,
            headers=API_HEADERS
        )
        return response.json()
    except Exception as e:
        return {"error": str(e)}


def predict_meddra_terms(
    patient_condition: str,
    top_k: int = 5,
    threshold: float = 0.3,
    include_hierarchy: bool = True,
    include_synonyms: bool = True
) -> Dict[str, Any]:
    """Call the MedDRA prediction API."""
    try:
        response = requests.post(
            f"{BACKEND_URL}/meddra/predict",
            json={
                "patient_condition": patient_condition,
                "top_k": top_k,
                "threshold": threshold,
                "include_hierarchy": include_hierarchy,
                "include_synonyms": include_synonyms
            },
            timeout=30,
            headers=API_HEADERS
        )
        return response.json()
    except Exception as e:
        return {"error": str(e)}


def get_meddra_stats() -> Dict[str, Any]:
    """Get MedDRA predictor statistics."""
    try:
        response = requests.get(f"{BACKEND_URL}/meddra/stats", timeout=5, headers=API_HEADERS)
        return response.json()
    except Exception as e:
        return {"error": str(e)}


# ============================================================================
# UI Components
# ============================================================================

def render_top_bar():
    """Render the top navigation bar with user info."""
    # Colorful gradient header
    st.markdown("""
    <div style="
        background: linear-gradient(135deg, #667eea 0%, #764ba2 25%, #f093fb 50%, #f5576c 75%, #4facfe 100%);
        padding: 1rem 2rem;
        border-radius: 12px;
        margin-bottom: 1rem;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
    ">
        <div style="display: flex; justify-content: space-between; align-items: center;">
            <div style="display: flex; align-items: center; gap: 12px;">
                <span style="font-size: 2.5rem;">🏥</span>
                <div>
                    <h1 style="margin: 0; color: white; font-size: 1.8rem; font-weight: 700; text-shadow: 2px 2px 4px rgba(0,0,0,0.2);">
                        Medical Coding Intelligence Platform
                    </h1>
                    <p style="margin: 0; color: rgba(255,255,255,0.9); font-size: 0.95rem;">
                        AI-Powered ICD-10 & MedDRA Prediction | Code Validation | Risk Analysis
                    </p>
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # User info bar
    col1, col2, col3 = st.columns([2, 4, 2])
    
    with col1:
        user = st.session_state.user
        st.markdown(f"""
        <div style="display: flex; align-items: center; gap: 10px; padding: 8px 0;">
            <div style="
                width: 40px; height: 40px; 
                background: linear-gradient(135deg, #667eea, #764ba2); 
                border-radius: 50%; 
                display: flex; align-items: center; justify-content: center;
                color: white; font-weight: bold; font-size: 1.1rem;
            ">{user['name'][0].upper()}</div>
            <div>
                <div style="font-weight: 600; color: #333;">{user['name']}</div>
                <div style="font-size: 0.8rem; color: #888;">{user['role'].title()}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        # Backend status indicator
        health = check_backend_health()
        if health.get("status") == "healthy":
            status_color = "#28a745"
            status_text = "Connected"
            status_icon = "✅"
        elif health.get("status") == "degraded":
            status_color = "#ffc107"
            status_text = "Degraded"
            status_icon = "⚠️"
        else:
            status_color = "#dc3545"
            status_text = "Disconnected"
            status_icon = "❌"
        
        st.markdown(f"""
        <div style="text-align: center; padding: 12px 0;">
            <span style="
                display: inline-flex; align-items: center; gap: 8px;
                background: {status_color}15; 
                padding: 6px 16px; 
                border-radius: 20px;
                border: 1px solid {status_color}40;
            ">
                <span>{status_icon}</span>
                <span style="color: {status_color}; font-weight: 500;">Backend: {status_text}</span>
            </span>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        col_space, col_logout = st.columns([2, 1])
        with col_logout:
            if st.button("🚪 Logout", key="logout_btn", type="secondary"):
                logout()
    
    st.markdown("")


def render_settings_panel():
    """Render a collapsible settings panel."""
    with st.expander("⚙️ Advanced Settings", expanded=False):
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            threshold = st.slider(
                "Prediction Threshold",
                min_value=0.1,
                max_value=0.9,
                value=0.3,
                step=0.1,
                help="Minimum confidence score for predictions"
            )
        
        with col2:
            top_k = st.slider(
                "Max Predictions",
                min_value=5,
                max_value=20,
                value=10,
                help="Maximum number of codes to predict"
            )
        
        with col3:
            include_attention = st.checkbox(
                "Include Attention",
                value=True,
                help="Include attention weights for text highlighting"
            )
        
        with col4:
            include_synonyms = st.checkbox(
                "Include Synonyms",
                value=True,
                help="Include synonym terms in MedDRA predictions"
            )
        
        return threshold, top_k, include_attention, include_synonyms
    
    # Return defaults if expander is not expanded
    return 0.3, 10, True, True


def render_dashboard():
    """Render the main dashboard with quick stats and actions."""
    st.markdown("### Welcome back, " + st.session_state.user['name'] + "!")
    
    # Quick stats
    col1, col2, col3, col4 = st.columns(4)
    
    health = check_backend_health()
    
    with col1:
        st.markdown("""
        <div class="metric-card">
            <div style="font-size: 2rem; color: #1f77b4;">🔮</div>
            <div style="font-size: 1.5rem; font-weight: bold; color: #333;">ICD-10</div>
            <div style="color: #666; font-size: 0.9rem;">Code Prediction</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="metric-card">
            <div style="font-size: 2rem; color: #28a745;">🏷️</div>
            <div style="font-size: 1.5rem; font-weight: bold; color: #333;">MedDRA</div>
            <div style="color: #666; font-size: 0.9rem;">Term Mapping</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="metric-card">
            <div style="font-size: 2rem; color: #ffc107;">✅</div>
            <div style="font-size: 1.5rem; font-weight: bold; color: #333;">Validation</div>
            <div style="color: #666; font-size: 0.9rem;">Code Checker</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown("""
        <div class="metric-card">
            <div style="font-size: 2rem; color: #dc3545;">📊</div>
            <div style="font-size: 1.5rem; font-weight: bold; color: #333;">Risk</div>
            <div style="color: #666; font-size: 0.9rem;">Audit Analysis</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("")
    
    # System status
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("### System Status")
        
        status_data = []
        
        # Backend status
        if health.get("status") == "healthy":
            status_data.append({"Component": "Backend API", "Status": "Operational", "Details": f"v{health.get('version', '1.0.0')}"})
        else:
            status_data.append({"Component": "Backend API", "Status": "Issue", "Details": health.get("message", "Connection failed")})
        
        # Model status
        if health.get("model_loaded"):
            status_data.append({"Component": "ICD-10 Model", "Status": "Loaded", "Details": "ClinicalBERT"})
        else:
            status_data.append({"Component": "ICD-10 Model", "Status": "Not Loaded", "Details": "-"})
        
        # MedDRA status
        meddra_stats = get_meddra_stats()
        if meddra_stats.get("is_loaded"):
            status_data.append({"Component": "MedDRA Predictor", "Status": "Loaded", "Details": f"{meddra_stats.get('num_terms', 0)} terms"})
        else:
            status_data.append({"Component": "MedDRA Predictor", "Status": "Not Loaded", "Details": "-"})
        
        df_status = pd.DataFrame(status_data)
        st.dataframe(df_status, use_container_width=True, hide_index=True)
    
    with col2:
        st.markdown("### Quick Actions")
        
        if st.button("🔮 New Prediction", use_container_width=True, type="primary"):
            st.session_state.quick_action = "prediction"
        
        if st.button("✅ Validate Codes", use_container_width=True):
            st.session_state.quick_action = "validation"
        
        if st.button("📊 Risk Analysis", use_container_width=True):
            st.session_state.quick_action = "risk"


def render_header():
    """Render the main header - kept for backward compatibility."""
    pass  # Now handled by render_top_bar()


def render_sidebar():
    """Render the sidebar - kept for backward compatibility but returns defaults."""
    return "🔮 Code Prediction", 0.3, 10


def render_prediction_page(threshold: float, top_k: int):
    """Render the code prediction page."""
    st.header("🔮 ICD-10 Code Prediction")
    st.markdown("Enter clinical text to predict relevant ICD-10 diagnosis codes.")
    
    # Input section
    col1, col2 = st.columns([2, 1])
    
    with col1:
        clinical_text = st.text_area(
            "Clinical Text",
            height=200,
            placeholder="""Enter clinical notes here...

Example:
Patient is a 65-year-old male with history of hypertension and type 2 diabetes mellitus.
Presents today with chest pain and shortness of breath for the past 2 days.
Blood pressure 160/95, heart rate 88, SpO2 94% on room air.
ECG shows ST depression in leads V3-V6.""",
            help="Enter the clinical documentation for code prediction"
        )
    
    with col2:
        st.markdown("**Quick Examples:**")
        examples = {
            "Cardiac": "Patient with chest pain, history of coronary artery disease and hypertension. ECG shows ST changes.",
            "Respiratory": "COPD exacerbation with shortness of breath, productive cough, and decreased O2 saturation.",
            "Diabetes": "Type 2 diabetes mellitus with peripheral neuropathy. HbA1c 8.5%. Foot exam shows decreased sensation.",
            "Renal": "Chronic kidney disease stage 3, on dialysis. eGFR 35. History of hypertension and diabetes."
        }
        
        for name, text in examples.items():
            if st.button(f"📋 {name}", key=f"example_{name}"):
                st.session_state.clinical_text = text
                st.rerun()
    
    # Use session state for clinical text
    if 'clinical_text' in st.session_state:
        clinical_text = st.session_state.clinical_text
        del st.session_state.clinical_text
    
    # Prediction button
    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        predict_button = st.button("🔍 Predict Codes", type="primary", use_container_width=True)
    
    if predict_button and clinical_text:
        with st.spinner("Analyzing clinical text..."):
            result = predict_codes(
                clinical_text=clinical_text,
                top_k=top_k,
                threshold=threshold,
                include_attention=True
            )
        
        if "error" in result:
            st.error(f"Error: {result['error']}")
        else:
            render_prediction_results(result, clinical_text)
    
    elif predict_button:
        st.warning("Please enter clinical text first.")


def render_prediction_results(result: Dict, clinical_text: str):
    """Render prediction results with visualizations."""
    predictions = result.get("predictions", [])
    processing_time = result.get("processing_time_ms", 0)
    text_highlights = result.get("text_highlights", [])
    
    # Metrics row
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Codes Predicted", len(predictions))
    col2.metric("Processing Time", f"{processing_time:.0f} ms")
    col3.metric("Input Length", f"{result.get('input_length', 0)} tokens")
    col4.metric("Model Version", result.get("model_version", "N/A"))
    
    st.divider()
    
    # Results in two columns
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📋 Predicted ICD-10 Codes")
        
        if predictions:
            for pred in predictions:
                confidence = pred.get("confidence", 0)
                color = "#28a745" if confidence > 0.7 else "#ffc107" if confidence > 0.5 else "#fd7e14"
                
                st.markdown(f"""
                <div class="code-card">
                    <strong style="color: {color};">{pred['code']}</strong> 
                    <span style="float: right; background: {color}; color: white; padding: 2px 8px; border-radius: 10px;">
                        {confidence:.1%}
                    </span>
                    <br/>
                    <small>{pred.get('description', 'No description')}</small>
                    <br/>
                    <small style="color: #666;">Category: {pred.get('category', 'N/A')}</small>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("No codes predicted above the threshold.")
    
    with col2:
        st.subheader("📊 Confidence Distribution")
        
        if predictions:
            # Create confidence chart
            df = pd.DataFrame(predictions)
            fig = px.bar(
                df,
                x='code',
                y='confidence',
                color='confidence',
                color_continuous_scale='Viridis',
                labels={'code': 'ICD-10 Code', 'confidence': 'Confidence'},
                title='Prediction Confidence Scores'
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, width='stretch', key="icd10_confidence_chart")
    
    # Text highlighting section
    if text_highlights:
        st.divider()
        st.subheader("🔍 Text Analysis - Key Phrases")
        
        # Highlight text
        highlighted_text = clinical_text
        
        # Sort by position descending to avoid offset issues
        sorted_highlights = sorted(text_highlights, key=lambda x: x.get('start', 0), reverse=True)
        
        for highlight in sorted_highlights[:10]:
            text = highlight.get('text', '')
            weight = highlight.get('weight', 0)
            if text and weight > 0.1:
                intensity = min(255, int(weight * 500))
                highlighted_text = highlighted_text.replace(
                    text,
                    f'<span style="background: rgba(255,255,0,{weight*2}); padding: 0 2px;">{text}</span>',
                    1
                )
        
        st.markdown(f"<div style='background: #f8f9fa; padding: 1rem; border-radius: 8px;'>{highlighted_text}</div>", unsafe_allow_html=True)


def render_validation_page():
    """Render the code validation page."""
    st.header("✅ Code Validation")
    st.markdown("Validate ICD-10 and CPT codes for consistency and compliance.")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("ICD-10 Codes")
        icd_input = st.text_area(
            "Enter ICD-10 codes (one per line)",
            height=150,
            placeholder="I10\nE11.9\nJ44.1\nN18.3",
            help="Enter ICD-10 diagnosis codes"
        )
        icd_codes = [c.strip().upper() for c in icd_input.split('\n') if c.strip()]
    
    with col2:
        st.subheader("CPT Codes (Optional)")
        cpt_input = st.text_area(
            "Enter CPT codes (one per line)",
            height=150,
            placeholder="99213\n93000\n71046",
            help="Enter CPT procedure codes"
        )
        cpt_codes = [c.strip() for c in cpt_input.split('\n') if c.strip()]
    
    # Patient information
    st.subheader("Patient Information (Optional)")
    col1, col2 = st.columns(2)
    
    with col1:
        patient_age = st.number_input(
            "Patient Age",
            min_value=0,
            max_value=150,
            value=None,
            help="Patient age for age-specific validation"
        )
    
    with col2:
        patient_gender = st.selectbox(
            "Patient Gender",
            options=[None, "M", "F", "O", "U"],
            format_func=lambda x: {"M": "Male", "F": "Female", "O": "Other", "U": "Unknown", None: "Not specified"}.get(x),
            help="Patient gender for gender-specific validation"
        )
    
    # Validate button
    if st.button("✅ Validate Codes", type="primary"):
        if icd_codes:
            with st.spinner("Validating codes..."):
                result = validate_codes(
                    icd_codes=icd_codes,
                    cpt_codes=cpt_codes if cpt_codes else None,
                    patient_age=patient_age,
                    patient_gender=patient_gender
                )
            
            if "error" in result:
                st.error(f"Error: {result['error']}")
            else:
                render_validation_results(result)
        else:
            st.warning("Please enter at least one ICD-10 code.")


def render_validation_results(result: Dict):
    """Render validation results."""
    is_valid = result.get("is_valid", False)
    issues = result.get("issues", [])
    valid_codes = result.get("valid_codes", [])
    invalid_codes = result.get("invalid_codes", [])
    warnings = result.get("warnings", [])
    
    # Overall status
    if is_valid:
        st.success("✅ All codes passed validation!")
    else:
        st.error("❌ Validation issues found")
    
    # Metrics
    col1, col2, col3 = st.columns(3)
    col1.metric("Valid Codes", len(valid_codes))
    col2.metric("Invalid Codes", len(invalid_codes))
    col3.metric("Issues Found", len(issues))
    
    st.divider()
    
    # Issues
    if issues:
        st.subheader("⚠️ Validation Issues")
        for issue in issues:
            severity = issue.get("severity", "warning")
            card_class = "error-card" if severity == "error" else "warning-card"
            
            st.markdown(f"""
            <div class="{card_class}">
                <strong>{issue.get('code', 'N/A')}</strong> - {issue.get('issue_type', 'Unknown')}
                <br/>
                {issue.get('message', '')}
                <br/>
                <small><em>Suggestion: {issue.get('suggestion', 'N/A')}</em></small>
            </div>
            """, unsafe_allow_html=True)
    
    # Warnings
    if warnings:
        st.subheader("💡 Warnings")
        for warning in warnings:
            st.warning(warning)
    
    # Code summary
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("✅ Valid Codes")
        for code in valid_codes:
            st.markdown(f"<div class='code-card'><strong>{code}</strong></div>", unsafe_allow_html=True)
    
    with col2:
        st.subheader("❌ Invalid Codes")
        for code in invalid_codes:
            st.markdown(f"<div class='error-card'><strong>{code}</strong></div>", unsafe_allow_html=True)


def render_risk_page():
    """Render the audit risk analysis page."""
    st.header("📊 Audit Risk Analysis")
    st.markdown("Analyze claims for audit risk and potential revenue impact.")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Claim Information")
        
        icd_input = st.text_area(
            "ICD-10 Codes (one per line)",
            height=100,
            placeholder="I50.9\nI10\nE11.9",
            help="Enter ICD-10 diagnosis codes"
        )
        icd_codes = [c.strip().upper() for c in icd_input.split('\n') if c.strip()]
        
        cpt_input = st.text_area(
            "CPT Codes (one per line)",
            height=80,
            placeholder="99223\n93000",
            help="Enter CPT procedure codes"
        )
        cpt_codes = [c.strip() for c in cpt_input.split('\n') if c.strip()]
        
        claim_amount = st.number_input(
            "Claim Amount ($)",
            min_value=0.0,
            value=500.0,
            step=50.0,
            help="Total claim amount in USD"
        )
    
    with col2:
        st.subheader("Additional Details")
        
        provider_specialty = st.selectbox(
            "Provider Specialty",
            options=[
                None, "primary_care", "internal_medicine", "cardiology",
                "pulmonology", "nephrology", "surgery", "emergency",
                "radiology", "other"
            ],
            format_func=lambda x: x.replace('_', ' ').title() if x else "Not specified"
        )
        
        patient_age = st.number_input(
            "Patient Age",
            min_value=0,
            max_value=150,
            value=65,
            help="Patient age in years"
        )
        
        length_of_stay = st.number_input(
            "Length of Stay (days)",
            min_value=0,
            value=0,
            help="For inpatient stays"
        )
    
    # Analyze button
    if st.button("📊 Analyze Risk", type="primary"):
        if icd_codes:
            with st.spinner("Analyzing risk..."):
                result = analyze_audit_risk(
                    icd_codes=icd_codes,
                    cpt_codes=cpt_codes if cpt_codes else None,
                    claim_amount=claim_amount,
                    provider_specialty=provider_specialty,
                    patient_age=patient_age,
                    length_of_stay=length_of_stay if length_of_stay > 0 else None
                )
            
            if "error" in result:
                st.error(f"Error: {result['error']}")
            else:
                render_risk_results(result, claim_amount)
        else:
            st.warning("Please enter at least one ICD-10 code.")


def render_risk_results(result: Dict, claim_amount: float):
    """Render audit risk analysis results."""
    risk_score = result.get("risk_score", 0)
    risk_level = result.get("risk_level", "unknown")
    anomaly_detected = result.get("anomaly_detected", False)
    risk_factors = result.get("risk_factors", [])
    revenue_impact = result.get("estimated_revenue_impact")
    recommendations = result.get("recommendations", [])
    confidence = result.get("confidence", 0)
    
    # Risk level colors
    risk_colors = {
        "low": "#28a745",
        "medium": "#ffc107",
        "high": "#fd7e14",
        "critical": "#dc3545"
    }
    risk_color = risk_colors.get(risk_level, "#666")
    
    # Header metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card" style="text-align: center;">
            <h4>Risk Score</h4>
            <h2 style="color: {risk_color};">{risk_score:.1%}</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card" style="text-align: center;">
            <h4>Risk Level</h4>
            <h2 style="color: {risk_color};">{risk_level.upper()}</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="metric-card" style="text-align: center;">
            <h4>Anomaly Detected</h4>
            <h2 style="color: {'#dc3545' if anomaly_detected else '#28a745'};">
                {'⚠️ YES' if anomaly_detected else '✅ NO'}
            </h2>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown(f"""
        <div class="metric-card" style="text-align: center;">
            <h4>Confidence</h4>
            <h2>{confidence:.1%}</h2>
        </div>
        """, unsafe_allow_html=True)
    
    st.divider()
    
    # Risk gauge and impact
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🎯 Risk Assessment")
        
        # Risk gauge chart
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=risk_score * 100,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Audit Risk Score"},
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': risk_color},
                'steps': [
                    {'range': [0, 25], 'color': "#d4edda"},
                    {'range': [25, 50], 'color': "#fff3cd"},
                    {'range': [50, 75], 'color': "#ffe5d0"},
                    {'range': [75, 100], 'color': "#f8d7da"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 75
                }
            }
        ))
        fig.update_layout(height=300)
        st.plotly_chart(fig, width='stretch', key="risk_gauge_chart")
    
    with col2:
        st.subheader("💰 Revenue Impact")
        
        if revenue_impact:
            st.metric(
                "Estimated Revenue at Risk",
                f"${revenue_impact:,.2f}",
                delta=f"-{(revenue_impact/claim_amount)*100:.1f}%" if claim_amount > 0 else None,
                delta_color="inverse"
            )
            
            # Impact breakdown
            st.progress(min(revenue_impact / claim_amount, 1.0) if claim_amount > 0 else 0)
            st.caption(f"Potential loss: {(revenue_impact/claim_amount)*100:.1f}% of claim" if claim_amount > 0 else "")
        else:
            st.info("Revenue impact not calculated")
    
    st.divider()
    
    # Risk factors and recommendations
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("⚠️ Risk Factors")
        
        if risk_factors:
            for factor in risk_factors:
                impact = factor.get("impact", 0)
                impact_color = "#dc3545" if impact > 0.2 else "#ffc107" if impact > 0.1 else "#28a745"
                
                st.markdown(f"""
                <div class="warning-card">
                    <strong style="color: {impact_color};">{factor.get('factor', 'Unknown')}</strong>
                    <span style="float: right;">Impact: {impact:.0%}</span>
                    <br/>
                    <small>{factor.get('description', '')}</small>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.success("No significant risk factors identified")
    
    with col2:
        st.subheader("💡 Recommendations")
        
        if recommendations:
            for i, rec in enumerate(recommendations, 1):
                st.markdown(f"**{i}.** {rec}")
        else:
            st.info("No specific recommendations at this time")


def render_meddra_page(threshold: float, top_k: int):
    """Render the MedDRA term prediction page."""
    st.header("🏷️ MedDRA Term Prediction")
    st.markdown("""
    Map patient conditions to **MedDRA (Medical Dictionary for Regulatory Activities)** terms using transformer-based semantic matching.
    
    MedDRA is a standardized medical terminology used for regulatory communication and adverse event reporting.
    """)
    
    # Show MedDRA stats
    stats = get_meddra_stats()
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        is_loaded = stats.get("is_loaded", False)
        st.metric("Model Status", "Loaded" if is_loaded else "Not Loaded")
    
    with col2:
        st.metric("MedDRA Terms", stats.get("num_terms", "N/A"))
    
    with col3:
        model_name = stats.get("model_name", "N/A")
        st.metric("Transformer", model_name.upper() if model_name else "N/A")
    
    with col4:
        device = stats.get("device", "N/A")
        st.metric("Device", device.upper() if device else "N/A")
    
    st.divider()
    
    # Input section
    col1, col2 = st.columns([2, 1])
    
    with col1:
        patient_condition = st.text_area(
            "Patient Condition Description",
            height=150,
            placeholder="""Enter patient condition or symptoms here...

Example:
Patient experiencing severe headache with nausea, dizziness, and sensitivity to light.
Also reports fatigue and difficulty sleeping.""",
            help="Describe the patient's condition, symptoms, or adverse events"
        )
    
    with col2:
        st.markdown("**Quick Examples:**")
        examples = {
            "Neurological": "Patient has severe headache with dizziness, tremor, and numbness in extremities",
            "GI Symptoms": "Nausea, vomiting, abdominal pain, and diarrhea for the past 3 days",
            "Cardiac": "Palpitations, chest pain, rapid heartbeat, and shortness of breath",
            "Dermatological": "Skin rash with itching, redness, and swelling on arms and legs",
            "Psychiatric": "Anxiety, depression, insomnia, and decreased appetite"
        }
        
        for name, text in examples.items():
            if st.button(f"📋 {name}", key=f"meddra_example_{name}"):
                st.session_state.meddra_condition = text
                st.rerun()
    
    # Use session state for condition
    if 'meddra_condition' in st.session_state:
        patient_condition = st.session_state.meddra_condition
        del st.session_state.meddra_condition
    
    # Options
    col1, col2 = st.columns(2)
    with col1:
        include_hierarchy = st.checkbox("Include MedDRA Hierarchy", value=True, help="Show full hierarchy: SOC → HLGT → HLT → PT → LLT")
    with col2:
        include_synonyms = st.checkbox("Include Synonyms", value=True, help="Show synonyms for matched terms")
    
    # Predict button
    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        predict_button = st.button("🔍 Predict MedDRA Terms", type="primary", use_container_width=True)
    
    if predict_button and patient_condition:
        with st.spinner("Analyzing condition using transformer model..."):
            result = predict_meddra_terms(
                patient_condition=patient_condition,
                top_k=top_k,
                threshold=threshold,
                include_hierarchy=include_hierarchy,
                include_synonyms=include_synonyms
            )
        
        if "error" in result:
            st.error(f"❌ Error: {result['error']}")
        elif "detail" in result:
            st.warning(f"⚠️ {result['detail']}")
        else:
            # Display results
            predictions = result.get("predictions", [])
            
            # Summary metrics
            st.subheader("📊 Results Summary")
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Terms Found", len(predictions))
            with col2:
                st.metric("Processing Time", f"{result.get('processing_time_ms', 0):.1f}ms")
            with col3:
                st.metric("Terms Evaluated", result.get("num_terms_evaluated", 0))
            with col4:
                transformer = result.get("transformer_model", "").split("/")[-1][:20]
                st.metric("Model", transformer or "N/A")
            
            st.divider()
            
            # Predictions
            if predictions:
                st.subheader("🏷️ Predicted MedDRA Terms")
                
                for i, pred in enumerate(predictions, 1):
                    confidence = pred.get("confidence", 0)
                    similarity = pred.get("semantic_similarity", 0)
                    
                    # Color based on confidence
                    if confidence >= 0.8:
                        color = "#28a745"  # Green
                    elif confidence >= 0.6:
                        color = "#17a2b8"  # Blue
                    elif confidence >= 0.4:
                        color = "#ffc107"  # Yellow
                    else:
                        color = "#6c757d"  # Gray
                    
                    with st.expander(
                        f"**{i}. {pred.get('llt_name', 'Unknown')}** | Confidence: {confidence:.1%} | Similarity: {similarity:.1%}",
                        expanded=(i <= 3)
                    ):
                        col1, col2 = st.columns([2, 1])
                        
                        with col1:
                            st.markdown(f"**LLT Code:** `{pred.get('llt_code', 'N/A')}`")
                            st.markdown(f"**LLT Name:** {pred.get('llt_name', 'N/A')}")
                            
                            # Display hierarchy if available
                            hierarchy = pred.get("hierarchy")
                            if hierarchy:
                                st.markdown("---")
                                st.markdown("**MedDRA Hierarchy:**")
                                st.markdown(f"- **SOC:** {hierarchy.get('soc_name', 'N/A')} (`{hierarchy.get('soc_code', '')}`)")
                                st.markdown(f"- **HLGT:** {hierarchy.get('hlgt_name', 'N/A')} (`{hierarchy.get('hlgt_code', '')}`)")
                                st.markdown(f"- **HLT:** {hierarchy.get('hlt_name', 'N/A')} (`{hierarchy.get('hlt_code', '')}`)")
                                st.markdown(f"- **PT:** {hierarchy.get('pt_name', 'N/A')} (`{hierarchy.get('pt_code', '')}`)")
                            
                            # Display synonyms if available
                            synonyms = pred.get("synonyms")
                            if synonyms:
                                st.markdown("---")
                                st.markdown(f"**Synonyms:** {', '.join(synonyms)}")
                        
                        with col2:
                            # Confidence gauge
                            fig = go.Figure(go.Indicator(
                                mode="gauge+number",
                                value=confidence * 100,
                                domain={'x': [0, 1], 'y': [0, 1]},
                                title={'text': "Confidence %"},
                                gauge={
                                    'axis': {'range': [0, 100]},
                                    'bar': {'color': color},
                                    'steps': [
                                        {'range': [0, 40], 'color': "#f0f0f0"},
                                        {'range': [40, 60], 'color': "#e0e0e0"},
                                        {'range': [60, 80], 'color': "#d0d0d0"},
                                        {'range': [80, 100], 'color': "#c0c0c0"}
                                    ],
                                }
                            ))
                            fig.update_layout(height=200, margin=dict(l=20, r=20, t=40, b=20))
                            st.plotly_chart(fig, width='stretch', key=f"meddra_confidence_gauge_{i}")
                
                # Create a summary table
                st.subheader("📋 Summary Table")
                df_data = []
                for pred in predictions:
                    hierarchy = pred.get("hierarchy", {})
                    df_data.append({
                        "LLT Code": pred.get("llt_code", ""),
                        "Term Name": pred.get("llt_name", ""),
                        "Confidence": f"{pred.get('confidence', 0):.1%}",
                        "Similarity": f"{pred.get('semantic_similarity', 0):.1%}",
                        "SOC": hierarchy.get("soc_name", "") if hierarchy else "",
                        "PT": hierarchy.get("pt_name", "") if hierarchy else ""
                    })
                
                df = pd.DataFrame(df_data)
                st.dataframe(df, use_container_width=True, hide_index=True)
                
                # Download option
                csv = df.to_csv(index=False)
                st.download_button(
                    "📥 Download Results as CSV",
                    csv,
                    "meddra_predictions.csv",
                    "text/csv",
                    key="download_meddra"
                )
            else:
                st.info("No MedDRA terms found matching the condition. Try adjusting the threshold or providing more details.")
    
    elif predict_button and not patient_condition:
        st.warning("⚠️ Please enter a patient condition description")
    
    # Info section
    st.divider()
    with st.expander("ℹ️ About MedDRA Hierarchy"):
        st.markdown("""
        **MedDRA (Medical Dictionary for Regulatory Activities)** is a hierarchical terminology with 5 levels:
        
        1. **SOC (System Organ Class)** - Highest level, groups terms by etiology, manifestation site, or purpose
        2. **HLGT (High Level Group Term)** - Groups HLTs by anatomy, pathology, physiology, etiology, or function
        3. **HLT (High Level Term)** - Groups related PTs by important shared attributes
        4. **PT (Preferred Term)** - Distinct descriptor for a symptom, sign, disease, diagnosis, etc.
        5. **LLT (Lowest Level Term)** - Most specific level, includes synonyms and lexical variants
        
        **Transformer Models Used:**
        - **PubMedBERT** - Pre-trained on PubMed abstracts and full text
        - **BioBERT** - Pre-trained on biomedical literature
        - **ClinicalBERT** - Pre-trained on clinical notes (MIMIC-III)
        - **SapBERT** - Specialized for medical entity linking
        """)


def render_about_page():
    """Render the about page."""
    st.header("ℹ️ About")
    
    st.markdown("""
    ## Medical Coding Intelligence Platform
    
    This platform provides AI-powered tools for medical coding, validation, and risk analysis.
    
    ### Features
    
    - **🔮 ICD-10 Code Prediction**: Use ClinicalBERT to predict diagnosis codes from clinical text
    - **🏷️ MedDRA Term Prediction**: Map patient conditions to MedDRA dictionary terms using transformer models
    - **✅ Code Validation**: Validate ICD-10 and CPT codes for compliance and consistency
    - **📊 Risk Analysis**: Assess audit risk and estimate revenue impact using ML
    
    ### Technology Stack
    
    - **NLP Model**: ClinicalBERT / BioBERT for clinical text understanding
    - **MedDRA Matching**: PubMedBERT / SapBERT for semantic term matching
    - **ML Models**: Isolation Forest for anomaly detection, XGBoost for risk prediction
    - **Backend**: FastAPI with async support
    - **Frontend**: Streamlit for interactive UI
    
    ### Usage Notes
    
    - This is a **student project** for educational purposes
    - Predictions should be reviewed by qualified medical coders
    - Not intended for actual clinical or billing use
    
    ### Data Privacy
    
    - No data is stored permanently
    - All processing happens in real-time
    - No PHI should be entered (use de-identified data)
    """)
    
    st.divider()
    
    st.subheader("🔗 Quick Links")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        **API Documentation**
        
        Access the FastAPI docs at:
        - [Swagger UI](/docs)
        - [ReDoc](/redoc)
        """)
    
    with col2:
        st.markdown("""
        **Resources**
        
        - [ICD-10 Guidelines](https://www.cdc.gov/nchs/icd/icd-10-cm.htm)
        - [ClinicalBERT Paper](https://arxiv.org/abs/1904.05342)
        """)
    
    with col3:
        st.markdown("""
        **Version Info**
        
        - Frontend: v1.0.0
        - Backend: v1.0.0
        - Model: ClinicalBERT
        """)


# ============================================================================
# Main Application
# ============================================================================

def main():
    """Main application entry point."""
    # Initialize session state
    init_session_state()
    
    # Check authentication
    if not st.session_state.authenticated:
        render_login_page()
        return
    
    # Render top bar with user info
    render_top_bar()
    
    # Settings panel (returns threshold and top_k)
    settings_result = render_settings_panel()
    if settings_result:
        threshold, top_k, include_attention, include_synonyms = settings_result
    else:
        threshold, top_k, include_attention, include_synonyms = 0.3, 10, True, True
    
    # Tab-based navigation
    tab_dashboard, tab_prediction, tab_meddra, tab_validation, tab_risk, tab_about = st.tabs([
        "📊 Dashboard",
        "🔮 ICD-10 Prediction",
        "🏷️ MedDRA Terms",
        "✅ Code Validation",
        "📈 Risk Analysis",
        "ℹ️ About"
    ])
    
    with tab_dashboard:
        render_dashboard()
    
    with tab_prediction:
        render_prediction_page(threshold, top_k)
    
    with tab_meddra:
        render_meddra_page(threshold, top_k)
    
    with tab_validation:
        render_validation_page()
    
    with tab_risk:
        render_risk_page()
    
    with tab_about:
        render_about_page()
    
    # Footer
    st.markdown("---")
    st.markdown(
        f"""
        <div style='text-align: center; color: #999; font-size: 0.85rem;'>
            Medical Coding Intelligence Platform | Session: {st.session_state.user['name']} ({st.session_state.user['role']}) | 
            © {datetime.now().year}
        </div>
        """,
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()