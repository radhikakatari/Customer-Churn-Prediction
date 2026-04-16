import streamlit as st
import pandas as pd
import numpy as np
import pickle
import joblib
from pathlib import Path

# Project paths (keeps paths relative and not hardcoded)
HERE = Path(__file__).parent
MODELS_DIR = HERE / "models"


@st.cache_resource
def load_artifacts():
    """Load model, scaler and column lists once per session."""
    model_path = MODELS_DIR / "churn_model.sav"
    scaler_path = MODELS_DIR / "scaler.sav"
    cols_path = MODELS_DIR / "feature_columns.pkl"
    numeric_path = MODELS_DIR / "numeric_features.pkl"

    artifacts = {}
    if model_path.exists():
        artifacts['model'] = joblib.load(model_path)
    else:
        artifacts['model'] = None

    if scaler_path.exists():
        artifacts['scaler'] = joblib.load(scaler_path)
    else:
        artifacts['scaler'] = None

    if cols_path.exists():
        artifacts['feature_columns'] = joblib.load(cols_path)
    else:
        artifacts['feature_columns'] = None

    if numeric_path.exists():
        artifacts['numeric_features'] = joblib.load(numeric_path)
    else:
        artifacts['numeric_features'] = None

    return artifacts


def preprocess_input(input_dict, feature_columns, numeric_features):
    """Turn a single input dict into a model-ready array using saved feature columns.

    - Applies one-hot encoding via pandas.get_dummies
    - Reindexes to `feature_columns` (filling missing with 0)
    - Returns DataFrame ready for scaling/prediction
    """
    df = pd.DataFrame([input_dict])

    # Ensure numeric conversions
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['MonthlyCharges'] = pd.to_numeric(df['MonthlyCharges'], errors='coerce')
    df['tenure'] = pd.to_numeric(df['tenure'], errors='coerce')

    # Fill any missing numeric with 0 (training notebook will choose how to handle otherwise)
    df[numeric_features] = df[numeric_features].fillna(0)

    # One-hot encode categorical features in the same way as training
    df_encoded = pd.get_dummies(df)

    # Align columns using pandas.concat + reindex (modern pandas approach)
    df_aligned = pd.concat([df_encoded], ignore_index=True).reindex(columns=feature_columns, fill_value=0)

    return df_aligned


def main():
    st.set_page_config(page_title="Customer Churn Prediction", layout="wide")

    # Professional UI/UX Design System
    st.markdown("""
    <style>
    /* ===== COLOR PALETTE ===== */
    :root {
        --primary: #2563eb;
        --primary-dark: #1d4ed8;
        --primary-light: #3b82f6;
        --success: #10b981;
        --danger: #ef4444;
        --dark-bg: #0f172a;
        --dark-secondary: #1e293b;
        --light-text: #e0e7ff;
        --muted-text: #94a3b8;
    }
    
    /* ===== GLOBAL STYLES ===== */
    * {
        margin: 0;
        padding: 0;
        box-sizing: border-box;
    }
    
    html, body {
        scroll-behavior: smooth;
    }
    
    /* ===== BACKGROUND & LAYOUT ===== */
    .main {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #0f172a 100%);
        min-height: 100vh;
        padding: 0;
    }
    
    [data-testid="stMainBlockContainer"] {
        background: transparent;
        max-width: 1400px;
        margin: 0 auto;
        padding: 40px 20px;
    }
    
    /* ===== HEADER SECTION ===== */
    .header-container {
        text-align: center;
        margin-bottom: 50px;
        padding: 40px 20px;
        background: linear-gradient(135deg, rgba(37, 99, 235, 0.1) 0%, rgba(59, 130, 246, 0.05) 100%);
        border-radius: 25px;
        border: 1px solid rgba(59, 130, 246, 0.2);
        box-shadow: 0 10px 40px rgba(37, 99, 235, 0.1);
        animation: slideDownIn 0.6s ease-out;
    }
    
    @keyframes slideDownIn {
        from {
            opacity: 0;
            transform: translateY(-30px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    .logo-text {
        font-size: 14px;
        color: var(--light-text);
        margin-bottom: 10px;
        font-weight: 500;
        letter-spacing: 2px;
        text-transform: uppercase;
    }
    
    /* ===== TYPOGRAPHY ===== */
    h1 {
        color: #ffffff;
        font-size: 48px;
        font-weight: 800;
        margin: 15px 0;
        letter-spacing: -1.5px;
        background: linear-gradient(135deg, #e0e7ff 0%, #bfdbfe 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    
    h2 {
        color: #e0e7ff;
        font-size: 32px;
        font-weight: 700;
        margin: 30px 0 20px 0;
        padding-bottom: 15px;
        border-bottom: 3px solid var(--primary);
        position: relative;
    }
    
    h2::after {
        content: '';
        position: absolute;
        bottom: -3px;
        left: 0;
        height: 3px;
        width: 100px;
        background: linear-gradient(90deg, var(--primary) 0%, transparent 100%);
    }
    
    h3 {
        color: #bfdbfe;
        font-size: 20px;
        font-weight: 600;
        margin: 20px 0 12px 0;
    }
    
    p, .stMarkdown, li {
        color: var(--light-text);
        font-size: 15px;
        line-height: 1.8;
        font-weight: 400;
    }
    
    /* ===== BUTTON SYSTEM ===== */
    .stButton > button {
        background: linear-gradient(135deg, var(--primary) 0%, var(--primary-dark) 100%);
        color: white;
        font-weight: 700;
        font-size: 16px;
        border: none;
        border-radius: 12px;
        padding: 16px 40px;
        transition: all 0.35s cubic-bezier(0.4, 0, 0.2, 1);
        box-shadow: 0 12px 35px rgba(37, 99, 235, 0.35);
        text-transform: uppercase;
        letter-spacing: 0.8px;
        cursor: pointer;
        width: 100%;
        position: relative;
        overflow: hidden;
    }
    
    .stButton > button::before {
        content: '';
        position: absolute;
        top: 0;
        left: -100%;
        width: 100%;
        height: 100%;
        background: rgba(255, 255, 255, 0.2);
        transition: left 0.3s ease;
    }
    
    .stButton > button:hover::before {
        left: 100%;
    }
    
    .stButton > button:hover {
        transform: translateY(-4px);
        box-shadow: 0 18px 50px rgba(37, 99, 235, 0.5);
        background: linear-gradient(135deg, var(--primary-dark) 0%, #1d4ed8 100%);
    }
    
    .stButton > button:active {
        transform: translateY(-1px);
        box-shadow: 0 8px 20px rgba(37, 99, 235, 0.3);
    }
    
    /* ===== FORM STYLING ===== */
    .stForm {
        /* subtle blue-tinted background to match the primary palette */
        background: linear-gradient(135deg, rgba(59,130,246,0.06) 0%, rgba(240,249,255,0.9) 100%);
        border-radius: 20px;
        padding: 50px;
        box-shadow: 0 25px 70px rgba(0,0,0,0.35), inset 0 1px 0 rgba(255,255,255,0.6);
        border: 2px solid rgba(59, 130, 246, 0.15);
        backdrop-filter: blur(15px);
        animation: fadeInUp 0.6s ease-out 0.2s both;
    }
    
    @keyframes fadeInUp {
        from {
            opacity: 0;
            transform: translateY(30px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    /* Form sections */
    .form-section {
        margin-bottom: 30px;
        padding-bottom: 30px;
        border-bottom: 1px solid rgba(59, 130, 246, 0.1);
    }
    
    .form-section:last-child {
        border-bottom: none;
    }
    
    /* ===== INPUT FIELDS ===== */
    .stSelectbox > div > div,
    .stNumberInput > div > div > input,
    .stTextInput > div > div > input {
        background-color: #f8fafc !important;
        border: 2px solid #e2e8f0 !important;
        border-radius: 12px !important;
        padding: 14px 16px !important;
        font-size: 15px !important;
        color: #1e293b !important;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
        font-weight: 500 !important;
    }
    
    .stSelectbox > div > div:hover,
    .stNumberInput > div > div > input:hover,
    .stTextInput > div > div > input:hover {
        border-color: var(--primary-light) !important;
        background-color: #ffffff !important;
        box-shadow: 0 0 0 4px rgba(59, 130, 246, 0.1) !important;
    }
    
    .stSelectbox > div > div:focus,
    .stNumberInput > div > div > input:focus,
    .stTextInput > div > div > input:focus {
        border-color: var(--primary) !important;
        background-color: #ffffff !important;
        box-shadow: 0 0 0 5px rgba(37, 99, 235, 0.15), 0 5px 15px rgba(37, 99, 235, 0.2) !important;
        outline: none !important;
    }
    
    /* ===== LABELS ===== */
    .stSelectbox > label,
    .stNumberInput > label,
    .stTextInput > label {
        color: #1e293b !important;
        font-weight: 700 !important;
        font-size: 14px !important;
        margin-bottom: 10px !important;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    /* ===== ALERT MESSAGES ===== */
    .stSuccess {
        background: linear-gradient(135deg, #ecfdf5 0%, #d1fae5 100%);
        border: 2px solid var(--success);
        border-radius: 15px;
        padding: 24px;
        color: #065f46;
        font-weight: 700;
        font-size: 16px;
        box-shadow: 0 12px 35px rgba(16, 185, 129, 0.25);
        margin-top: 20px;
        animation: slideInDown 0.4s ease-out;
    }
    
    .stError {
        background: linear-gradient(135deg, #fef2f2 0%, #fee2e2 100%);
        border: 2px solid var(--danger);
        border-radius: 15px;
        padding: 24px;
        color: #7f1d1d;
        font-weight: 700;
        font-size: 16px;
        box-shadow: 0 12px 35px rgba(239, 68, 68, 0.25);
        margin-top: 20px;
        animation: slideInDown 0.4s ease-out;
    }
    
    @keyframes slideInDown {
        from {
            opacity: 0;
            transform: translateY(-20px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    /* ===== INFO BOXES ===== */
    .stInfo {
        background: linear-gradient(135deg, rgba(59, 130, 246, 0.1) 0%, rgba(37, 99, 235, 0.08) 100%);
        border: 2px solid rgba(59, 130, 246, 0.3);
        border-radius: 15px;
        padding: 24px;
        color: #1e40af;
        font-weight: 600;
        font-size: 15px;
        box-shadow: 0 10px 30px rgba(59, 130, 246, 0.15);
    }
    
    /* ===== DIVIDER ===== */
    hr {
        border: none;
        height: 2px;
        background: linear-gradient(90deg, transparent 0%, rgba(255,255,255,0.2) 50%, transparent 100%);
        margin: 40px 0;
    }
    
    /* ===== LIST STYLING ===== */
    ul {
        margin-left: 20px;
        margin-top: 15px;
        margin-bottom: 15px;
    }
    
    li {
        margin-bottom: 14px;
        color: var(--light-text);
        font-size: 15px;
        line-height: 1.7;
        position: relative;
        padding-left: 10px;
    }
    
    li::before {
        content: '▹';
        position: absolute;
        left: 0;
        color: var(--primary);
        font-weight: bold;
    }
    
    /* ===== SCROLLBAR ===== */
    ::-webkit-scrollbar {
        width: 12px;
    }
    
    ::-webkit-scrollbar-track {
        background: rgba(255, 255, 255, 0.08);
        border-radius: 10px;
    }
    
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(135deg, var(--primary) 0%, var(--primary-dark) 100%);
        border-radius: 10px;
        transition: all 0.3s ease;
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: linear-gradient(135deg, var(--primary-dark) 0%, #1d4ed8 100%);
        box-shadow: 0 0 10px rgba(37, 99, 235, 0.3);
    }
    
    /* ===== FOOTER ===== */
    .footer {
        text-align: center;
        margin-top: 60px;
        padding: 30px;
        border-top: 1px solid rgba(255, 255, 255, 0.1);
        color: var(--muted-text);
        font-size: 13px;
    }
    </style>
    """, unsafe_allow_html=True)


def render_header():
    """Render professional header with branding"""
    st.markdown("""
    <div class="header-container">
        <div class="logo-text">✓ Predictive Analytics Platform</div>
        <h1>Customer Churn Prediction</h1>
        <p style="margin-top: 15px; font-size: 16px; color: #94a3b8;">
            Intelligent forecasting to identify at-risk customers before they leave
        </p>
    </div>
    """, unsafe_allow_html=True)


def render_navigation():
    """Render modern tab-based navigation"""
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("🏠 Home", use_container_width=True, key="nav_home"):
            st.session_state.page = "Home"
            st.rerun()
    
    with col2:
        if st.button("🔮 Make Prediction", use_container_width=True, key="nav_predict"):
            st.session_state.page = "Prediction"
            st.rerun()


def render_form_section(section_title, section_description, form_fields):
    """Render a form section with title and description"""
    st.markdown(f"<h3>{section_title}</h3>", unsafe_allow_html=True)
    st.markdown(f"<p style='margin-bottom: 20px; color: #94a3b8; font-size: 14px;'>{section_description}</p>", unsafe_allow_html=True)
    
    return form_fields()


def home_page():
    """Render home page with app information"""
    render_header()
    render_navigation()
    
    st.markdown("<hr>", unsafe_allow_html=True)
    
    # Overview Section
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="stInfo">
            <h3 style="color: #1e40af; margin-top: 0;">How It Works</h3>
            <ul>
                <li><strong>Analyze Patterns:</strong> Machine learning models analyze customer data and behavioral patterns</li>
                <li><strong>Predict Risk:</strong> Our models identify customers likely to churn with 78.7% accuracy</li>
                <li><strong>Take Action:</strong> Use predictions to implement targeted retention strategies</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="stInfo">
            <h3 style="color: #1e40af; margin-top: 0;">Model Performance</h3>
            <ul>
                <li><strong>Accuracy:</strong> 78.7% on test data</li>
                <li><strong>Precision:</strong> 59.3% (high confidence predictions)</li>
                <li><strong>Recall:</strong> 63.9% (catches majority of churners)</li>
                <li><strong>Algorithm:</strong> Random Forest (ensemble learning)</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<hr>", unsafe_allow_html=True)
    
    # Key Features
    st.markdown("<h2>Key Features</h2>", unsafe_allow_html=True)
    
    features = [
        ("Customer Segmentation", "Analyze churn patterns across demographic and service groups"),
        ("Risk Scoring", "Receive probability-based churn predictions for targeted action"),
        ("Service Analysis", "Understand how internet service, contracts, and payment methods affect churn"),
        ("Real-time Prediction", "Instant predictions on individual customer profiles"),
    ]
    
    cols = st.columns(2)
    for idx, (feature_title, feature_desc) in enumerate(features):
        with cols[idx % 2]:
            st.markdown(f"""
            <div style="
                background: linear-gradient(135deg, rgba(59, 130, 246, 0.1) 0%, rgba(37, 99, 235, 0.08) 100%);
                border: 2px solid rgba(59, 130, 246, 0.25);
                border-radius: 15px;
                padding: 25px;
                margin-bottom: 20px;
                transition: all 0.3s ease;
            ">
                <h3 style="color: #3b82f6; margin-top: 0; margin-bottom: 10px;">■ {feature_title}</h3>
                <p style="color: #94a3b8; margin: 0; font-size: 14px;">{feature_desc}</p>
            </div>
            """, unsafe_allow_html=True)
    
    st.markdown("<hr>", unsafe_allow_html=True)
    
    # Call to action
    st.markdown("""
    <div style="
        text-align: center;
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        border: 2px dashed rgba(59, 130, 246, 0.3);
        border-radius: 20px;
        padding: 40px;
        margin: 40px 0;
    ">
        <h3 style="color: #e0e7ff; margin-top: 0;">Ready to predict which customers will churn?</h3>
        
    </div>
    """, unsafe_allow_html=True)


def prediction_page():
    """Render prediction page with form"""
    render_header()
    render_navigation()
    
    st.markdown("<hr>", unsafe_allow_html=True)
    
    st.markdown("<h2>Customer Profile</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color: #94a3b8; margin-bottom: 30px;'>Enter customer details below for churn prediction</p>", unsafe_allow_html=True)
    
    with st.form("churn_prediction_form"):
        # Demographic Information
        st.markdown("<h3>Demographic Information</h3>", unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        
        with col1:
            gender = st.selectbox("Gender", ["Male", "Female"], key="gender")
        
        with col2:
            senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"], key="senior")
        
        col1, col2 = st.columns(2)
        
        with col1:
            partner = st.selectbox("Partner", ["No", "Yes"], key="partner")
        
        with col2:
            dependents = st.selectbox("Dependents", ["No", "Yes"], key="dependents")
        
        st.markdown("<hr>", unsafe_allow_html=True)
        
        # Account Information
        st.markdown("<h3>Account Information</h3>", unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        
        with col1:
            tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=12, key="tenure")
        
        with col2:
            monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=200.0, value=50.0, step=0.01, key="monthly")
        
        total_charges = st.number_input("Total Charges ($)", min_value=0.0, max_value=10000.0, value=600.0, step=0.01, key="total")
        
        st.markdown("<hr>", unsafe_allow_html=True)
        
        # Service Information
        st.markdown("<h3>Service Information</h3>", unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        
        with col1:
            internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"], key="internet")
        
        with col2:
            phone_service = st.selectbox("Phone Service", ["No", "Yes"], key="phone")
        
        col1, col2 = st.columns(2)
        
        with col1:
            contract_type = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"], key="contract")
        
        with col2:
            payment_method = st.selectbox("Payment Method", 
                                         ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"], 
                                         key="payment")
        
        st.markdown("<hr style='margin: 30px 0;'>", unsafe_allow_html=True)
        
        submitted = st.form_submit_button("🔮 Predict Churn Probability", use_container_width=True)
    
    if submitted:
        # Prepare input data
        input_data = {
            'gender': gender,
            'SeniorCitizen': 1 if senior_citizen == "Yes" else 0,
            'Partner': partner,
            'Dependents': dependents,
            'tenure': tenure,
            'PhoneService': phone_service,
            'InternetService': internet_service,
            'Contract': contract_type,
            'PaymentMethod': payment_method,
            'MonthlyCharges': monthly_charges,
            'TotalCharges': total_charges
        }
        
        try:
            # Load artifacts and make prediction
            artifacts = load_artifacts()
            if artifacts['model'] is None or artifacts['feature_columns'] is None or artifacts['scaler'] is None or artifacts['numeric_features'] is None:
                st.error('Model artifacts not found in models/. Run the training notebook to generate them.')
                return
            
            processed_input = preprocess_input(input_data, artifacts['feature_columns'], artifacts['numeric_features'])
            processed_input[artifacts['numeric_features']] = artifacts['scaler'].transform(processed_input[artifacts['numeric_features']])
            
            churn_probability = artifacts['model'].predict_proba(processed_input)[0][1] * 100
            stay_probability = 100 - churn_probability
            
            st.markdown("<hr>", unsafe_allow_html=True)
            st.markdown("<h2>Prediction Results</h2>", unsafe_allow_html=True)
            
            # Result Display with Visual Indicators
            col1, col2 = st.columns(2)
            
            with col1:
                if churn_probability >= 50:
                    st.markdown(f"""
                    <div style="
                        background: linear-gradient(135deg, #fef2f2 0%, #fee2e2 100%);
                        border: 3px solid #ef4444;
                        border-radius: 20px;
                        padding: 30px;
                        text-align: center;
                        box-shadow: 0 15px 40px rgba(239, 68, 68, 0.25);
                    ">
                        <h3 style="color: #7f1d1d; margin-top: 0; margin-bottom: 15px;">HIGH CHURN RISK</h3>
                        <div style="
                            font-size: 48px;
                            font-weight: 800;
                            color: #dc2626;
                            margin: 20px 0;
                        ">{churn_probability:.1f}%</div>
                        <p style="color: #991b1b; margin: 0; font-size: 14px; font-weight: 600;">Probability of customer churn</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div style="
                        background: linear-gradient(135deg, #ecfdf5 0%, #d1fae5 100%);
                        border: 3px solid #10b981;
                        border-radius: 20px;
                        padding: 30px;
                        text-align: center;
                        box-shadow: 0 15px 40px rgba(16, 185, 129, 0.25);
                    ">
                        <h3 style="color: #065f46; margin-top: 0; margin-bottom: 15px;">LOW CHURN RISK</h3>
                        <div style="
                            font-size: 48px;
                            font-weight: 800;
                            color: #059669;
                            margin: 20px 0;
                        ">{churn_probability:.1f}%</div>
                        <p style="color: #047857; margin: 0; font-size: 14px; font-weight: 600;">Probability of customer churn</p>
                    </div>
                    """, unsafe_allow_html=True)
            
            with col2:
                st.markdown(f"""
                <div style="
                    background: linear-gradient(135deg, rgba(59, 130, 246, 0.1) 0%, rgba(37, 99, 235, 0.08) 100%);
                    border: 2px solid rgba(59, 130, 246, 0.3);
                    border-radius: 20px;
                    padding: 30px;
                    text-align: center;
                    box-shadow: 0 15px 40px rgba(59, 130, 246, 0.15);
                ">
                    <h3 style="color: #3b82f6; margin-top: 0; margin-bottom: 15px;">RETENTION PROBABILITY</h3>
                    <div style="
                        font-size: 48px;
                        font-weight: 800;
                        color: #3b82f6;
                        margin: 20px 0;
                    ">{stay_probability:.1f}%</div>
                    <p style="color: #1e40af; margin: 0; font-size: 14px; font-weight: 600;">Probability of customer retention</p>
                </div>
                """, unsafe_allow_html=True)
            
            st.markdown("<hr>", unsafe_allow_html=True)
            
            # Recommendations
            st.markdown("<h2>Recommendations</h2>", unsafe_allow_html=True)
            
            if churn_probability >= 50:
                st.markdown("""
                <div class="stError">
                    <strong>🎯 High Priority Actions:</strong>
                    <ul style="margin-top: 12px;">
                        <li>Schedule immediate customer outreach and engagement call</li>
                        <li>Review service quality and satisfaction ratings</li>
                        <li>Consider retention incentives or service improvements</li>
                        <li>Analyze contract terms and competitive offers</li>
                    </ul>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="stSuccess">
                    <strong>✓ Maintain Current Strategy:</strong>
                    <ul style="margin-top: 12px;">
                        <li>Continue standard customer service protocols</li>
                        <li>Monitor service quality and satisfaction regularly</li>
                        <li>Focus efforts on high-risk customers</li>
                        <li>Invest in loyalty programs and upsell opportunities</li>
                    </ul>
                </div>
                """, unsafe_allow_html=True)
        
        except Exception as e:
            st.error(f"An error occurred during prediction: {str(e)}")


# ===== MAIN APP LOGIC =====
def main():
    # Page configuration
    st.set_page_config(
        page_title="Customer Churn Predictor",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="collapsed"
    )
    
    # Initialize session state
    if "page" not in st.session_state:
        st.session_state.page = "Home"
    
    # Render appropriate page
    if st.session_state.page == "Home":
        home_page()
    else:
        prediction_page()
    
    # Footer
    st.markdown("""
    <div class="footer">
        <p>© 2026 Customer Churn Prediction System | Powered by Machine Learning | All Rights Reserved</p>
        <p style="margin-top: 8px; font-size: 12px;">Model trained on Telco Customer Churn dataset with Random Forest Algorithm</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
