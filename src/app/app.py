import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
import io
import numpy as np
import sys
from pathlib import Path

# Add project root to path for imports
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Define model path directly (works when running directly or as module)
MODELS_DIR = PROJECT_ROOT / "models" / "saved"
ENSEMBLE_MODEL_PATH = MODELS_DIR / "ensemble_model.pkl"

# Convert to absolute path for reliability
ENSEMBLE_MODEL_PATH = ENSEMBLE_MODEL_PATH.resolve() 

# --- Lottie integration libraries and helper functions ---
try:
    from streamlit_lottie import st_lottie
    import requests

    LOTTIE_AVAILABLE = True

    def load_lottieurl(url):
        """Fetches Lottie animation data from a URL."""
        try:
            # Added a timeout for robustness against slow network requests
            r = requests.get(url, timeout=5)
            if r.status_code == 200:
                return r.json()
            return None
        except requests.exceptions.RequestException:
            # Catches network errors (e.g., DNS failure, timeout)
            return None

    # Load Lottie animations from public URLs
    lottie_loading = load_lottieurl("https://lottie.host/80e98038-f9b1-4f10-90c7-573522f281e4/U09yD2g7iQ.json")
    lottie_success = load_lottieurl("https://lottie.host/a61c47a9-e85c-4286-9818-a6d10f855d49/w77e3L1l8n.json")

except ImportError:
    # If the libraries are not installed, set LOTTIE_AVAILABLE to False and skip animations
    st.warning("Animation library (streamlit-lottie) or requests library not found. Dashboard will run without animations.")
    LOTTIE_AVAILABLE = False
    lottie_loading = None
    lottie_success = None
    
# --- ML Model Wrapper Function (DITTO SAME LOGIC) ---
# This function encapsulates your core prediction logic for reuse in both single and batch modes.
def predict_fraud(data: pd.DataFrame, model_path=None):
    """
    Performs feature engineering and prediction using the loaded model.
    The logic here is kept DITTO SAME as the original request.
    """
    if model_path is None:
        model_path = str(ENSEMBLE_MODEL_PATH)
    
    data_for_pred = data.copy()

    # DITTO SAME Feature Engineering
    if 'transaction_time' in data_for_pred.columns:
        data_for_pred['is_night'] = data_for_pred['transaction_time'].apply(lambda x: 1 if x <= 6 or x >= 22 else 0)
    if set(['transaction_amount','customer_age']).issubset(data_for_pred.columns):
        data_for_pred['amount_per_age'] = data_for_pred['transaction_amount'] / (data_for_pred['customer_age'] + 1)
    if 'merchant_category' in data_for_pred.columns:
        data_for_pred['is_high_risk_merchant'] = data_for_pred['merchant_category'].apply(lambda x: 1 if x in [1, 3] else 0)

    # Drop non-feature columns if present
    for col in ['transaction_id', 'is_fraud', 'location']:
        if col in data_for_pred.columns:
            data_for_pred = data_for_pred.drop(col, axis=1)

    try:
        model = joblib.load(model_path)

        # If the model is a Pipeline, it likely handles encoding internally.
        # Only manually encode categorical fields when it's NOT a Pipeline.
        try:
            from sklearn.pipeline import Pipeline  # type: ignore
            is_pipeline = isinstance(model, Pipeline)
        except Exception:
            is_pipeline = False

        if not is_pipeline:
            # Ensure categorical/string fields are numerically encoded for plain estimators
            channel_mapping = {'Online': 0, 'In-Store': 1, 'Mobile': 2}
            device_type_mapping = {'Desktop': 0, 'Mobile': 1, 'Tablet': 2}

            if 'channel' in data_for_pred.columns and data_for_pred['channel'].dtype == object:
                data_for_pred['channel'] = data_for_pred['channel'].map(channel_mapping).fillna(0).astype(int)
            if 'device_type' in data_for_pred.columns and data_for_pred['device_type'].dtype == object:
                data_for_pred['device_type'] = data_for_pred['device_type'].map(device_type_mapping).fillna(0).astype(int)
            if 'card_present' in data_for_pred.columns:
                data_for_pred['card_present'] = data_for_pred['card_present'].replace({True: 1, False: 0, 'Yes': 1, 'No': 0}).astype(int)

        # Align input columns to model's expected feature names and order, if available
        if hasattr(model, 'feature_names_in_'):
            expected_cols = list(model.feature_names_in_)

            # Fill any missing expected columns with sensible defaults
            defaults = {
                'card_present': 0,
                'channel': 'Online',
                'device_type': 'Mobile',
                'merchant_category': 1,
                'transaction_time': 12,
                'customer_age': 30,
                'transaction_amount': 0.0,
            }
            for c in expected_cols:
                if c not in data_for_pred.columns:
                    data_for_pred[c] = defaults.get(c, 0)

            # Ensure correct column order and drop extras
            data_for_pred = data_for_pred[expected_cols]

        predictions = model.predict(data_for_pred)
        probabilities = model.predict_proba(data_for_pred)[:, 1]
        
        # Create output DataFrame
        results = pd.DataFrame({
            'Prediction': predictions,
            'Fraud Probability': probabilities
        }, index=data.index)
        
        return results, None # Return results and no error
    except FileNotFoundError:
        # Try to use XGBoost model as fallback if ensemble is missing
        fallback_model = MODELS_DIR / "XGBoost_model.pkl"
        if fallback_model.exists():
            try:
                model = joblib.load(fallback_model)
                predictions = model.predict(data_for_pred)
                probabilities = model.predict_proba(data_for_pred)[:, 1]
                results = pd.DataFrame({
                    'Prediction': predictions,
                    'Fraud Probability': probabilities
                }, index=data.index)
                return results, "⚠️ Using XGBoost model (ensemble_model.pkl not found). Run scripts/create_ensemble_model.py to create the ensemble model."
            except:
                pass
        return None, f"🚫 Model file not found! Please ensure the model exists at: {model_path}\n\nTo create the ensemble model, run:\n  python scripts/create_ensemble_model.py\n\nOr run the training notebook: notebooks/training/model_training.ipynb"
    except Exception as e:
        return None, f"🚫 Error during prediction: {str(e)}"


# --- 1. CONFIGURATION ---
st.set_page_config(
    page_title="Fraud Detection Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for the new 3-section layout and light theme
st.markdown("""
<style>
    /* Streamlit Main App Padding */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        padding-left: 2rem;
        padding-right: 2rem;
    }
    /* H1 Title styling */
    h1.fraud-title {
        color: #FF4B4B; /* Streamlit red */
        text-align: center;
        font-size: 4em;
        font-weight: 900;
        margin-bottom: 0.5em;
        text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.1);
    }
    /* Wrapper for the three sections (tabs) with rounded borders */
    .stTabs {
        border: 2px solid #ccc; /* Light gray border */
        border-radius: 15px; /* Rounded edges */
        padding: 10px 20px 20px 20px; /* Padding inside the border */
        box-shadow: 0 8px 16px rgba(0, 0, 0, 0.1); /* Subtle shadow */
        margin-top: 1.5rem;
    }
    /* Style for the active tab content area */
    .stTabs [data-testid="stVerticalBlock"] {
        padding-top: 1rem;
    }
    /* Metric Card Customization - Adjusted for Light Theme */
    [data-testid="stMetric"] {
        background-color: #f0f2f6; /* Very light gray/white background */
        padding: 20px;
        border-radius: 10px;
        color: #333333; /* Dark text for contrast */
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.1);
        transition: transform 0.3s ease-in-out;
    }
    [data-testid="stMetric"]:hover {
        transform: translateY(-5px); /* Lift effect on hover */
    }
    /* Custom button styling for Manual Check */
    .stButton>button {
        background-color: #FF4B4B;
        color: white;
        border-radius: 8px;
        padding: 10px 20px;
        font-weight: bold;
        transition: background-color 0.3s;
    }
    .stButton>button:hover {
        background-color: #e63946;
    }
</style>
""", unsafe_allow_html=True)

# Extra styles for slide-in result popups
st.markdown("""
<style>
    .result-popup {
        border: 2px solid #ccc;
        border-radius: 12px;
        padding: 16px;
        background: #ffffff;
        box-shadow: 0 10px 20px rgba(0,0,0,0.12);
        opacity: 0;
        transform: translateY(20px);
        animation: slideIn 400ms ease-out forwards;
    }
    @keyframes slideIn {
        to { opacity: 1; transform: translateY(0); }
    }
    .result-badge {
        display: inline-block;
        padding: 6px 12px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 12px;
    }
    .badge-safe { background:#e6fff6; color:#0c9c75; border:1px solid #0c9c75; }
    .badge-fraud { background:#ffeaea; color:#c53030; border:1px solid #c53030; }

    /* Home cards: animated, hover popup details */
    .home-card {
        border-radius: 16px;
        background: linear-gradient(135deg, rgba(17,24,39,0.38), rgba(17,24,39,0.22)); /* darker glass for white text */
        border: 1.5px solid rgba(255,75,75,0.46); /* peach/red brand border */
        padding: 18px 18px 12px 18px;
        box-shadow: 0 10px 24px rgba(255,75,75,0.16), 0 6px 12px rgba(0,0,0,0.14);
        transition: transform .22s ease, box-shadow .22s ease, border-color .22s ease;
        position: relative;
        overflow: hidden;
        color: #ffffff; /* white text */
        opacity: 0;
        transform: translateY(10px) scale(0.99);
        animation: fadeSlideIn .5s ease-out forwards;
        backdrop-filter: blur(16px) saturate(125%);
        -webkit-backdrop-filter: blur(16px) saturate(125%);
    }
    .home-card:hover { transform: translateY(-4px) scale(1.05); box-shadow: 0 18px 36px rgba(255,75,75,0.24), 0 8px 16px rgba(0,0,0,0.16); border-color: rgba(255,75,75,0.72); }
    .home-card h4 { margin: 0 0 6px 0; letter-spacing: 0.3px; font-weight: 900; color: #ffffff; text-shadow: 0 1px 2px rgba(0,0,0,0.35); }
    .home-card p { margin: 0 0 8px 0; opacity: 0.98; color: #f8fafc; }
    .home-card ul, .home-card ol { margin: 0 0 0 18px; padding: 0; }
    .home-card .muted { opacity: 0.92; color: #e5e7eb; }
    @keyframes fadeSlideIn { to { opacity: 1; transform: translateY(0); } }
    /* glossy sheen overlay */
    .home-card::after {
        content: "";
        position: absolute;
        top: -40%; left: -40%; right: -40%; bottom: -40%;
        background: radial-gradient(closest-side, rgba(255,255,255,0.12), transparent 70%);
        transform: scale(0);
        transition: transform .28s ease;
        pointer-events: none;
    }
    .home-card:hover::after { transform: scale(1); }

    /* Improve Streamlit metric visibility across themes */
    [data-testid="stMetric"],
    [data-testid="stMetric"] * { color: #111827 !important; }
    [data-testid="stMetric"] {
        background: #f3f4f6 !important;
        border: 1px solid #e5e7eb;
    }
    [data-testid="stMetricValue"] { color: #111827 !important; }
    [data-testid="stMetricLabel"] { color: #374151 !important; }
    [data-testid="stMetricDelta"] { color: #374151 !important; }

    /* Brand buttons (match existing Streamlit button styling) */
    .brand-btn {
        display: inline-block;
        background-color: #FF4B4B;
        color: #ffffff !important;
        border-radius: 8px;
        padding: 10px 20px;
        font-weight: 700;
        text-decoration: none !important;
        transition: background-color 0.25s ease, transform 0.15s ease;
        border: 1px solid rgba(255,255,255,0.18);
        box-shadow: 0 6px 14px rgba(255,75,75,0.25);
    }
    .brand-btn:hover { background-color: #e63946; transform: translateY(-1px); }
    .brand-btn:active { transform: translateY(0); }
    /* Overlay popup for contact */
    .overlay-backdrop { position: fixed; inset: 0; background: rgba(0,0,0,0.45); z-index: 9998; pointer-events: auto; }
    .overlay-card { position: fixed; z-index: 9999; left: 50%; top: 50%; transform: translate(-50%, -50%);
        width: min(520px, 92vw); }
    .overlay-close { position: fixed; z-index: 10001; left: calc(50% + 240px); top: calc(50% - 240px); }
    @media (max-width: 600px) {
        .overlay-close { left: calc(50% + 40vw - 20px); top: calc(50% - 40vh + 10px); }
    }
</style>
""", unsafe_allow_html=True)


# --- H1 TITLE ---
st.markdown('<h1 class="fraud-title">AI FRAUD DETECTION</h1>', unsafe_allow_html=True)


# --- MAIN 4-SECTION LAYOUT (TABS) ---
tab_home, tab1, tab2, tab3 = st.tabs([
    "🏠 Home",
    "📊 Dashboard", 
    "📝 Check Your Transaction", 
    "📂 Check Your Transaction Dataset"
])

# =========================================================================
# === SECTION 0: HOME ===
# =========================================================================
# =========================================================================
# === SECTION 0: HOME (STABLE MODAL IMPLEMENTATION) ===
# =========================================================================
with tab_home:
    st.subheader("🏠 Home")
    st.markdown("Explore what this AI Fraud Detection app offers.")
    
    # Initialize UI state
    if 'show_about_us_popup' not in st.session_state:
        st.session_state.show_about_us_popup = False
    if 'show_contact_popup' not in st.session_state:
        st.session_state.show_contact_popup = False

    # --- Home Cards ---
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""<div class="home-card"><h4>Real‑time Check</h4><p><strong>Instant risk score</strong></p><p class="muted">Enter details → get probability</p></div>""", unsafe_allow_html=True)
    with c2:
        st.markdown("""<div class="home-card"><h4>Batch Analysis</h4><p><strong>Score thousands fast</strong></p><p class="muted">Aligned schema, highlights, export CSV</p></div>""", unsafe_allow_html=True)
    with c3:
        st.markdown("""<div class="home-card"><h4>Insights Dashboard</h4><p><strong>See trends</strong></p><p class="muted">KPIs, charts, recent risk</p></div>""", unsafe_allow_html=True)

    c4, c5, c6 = st.columns(3)
    with c4:
        st.markdown("""<div class="home-card"><h4>How It Works</h4><p><strong>Preprocess → Engineer → Predict</strong></p><p class="muted">Clean features, ensemble model, clear output</p></div>""", unsafe_allow_html=True)
    with c5:
        st.markdown("""<div class="home-card"><h4>Key Features</h4><p><strong>Single + batch</strong></p><p class="muted">Auto‑align, downloads, slick UI</p></div>""", unsafe_allow_html=True)
    with c6:
        st.markdown("""<div class="home-card"><h4>Use Cases</h4><p><strong>Banking, E‑com, Fintech</strong></p><p class="muted">Real‑time flags across channels</p></div>""", unsafe_allow_html=True)


    # Spacer and centered action buttons
    st.markdown("<div style='height:16px;'></div>", unsafe_allow_html=True)
    btn_cols = st.columns([1,1,1,1,1])
    with btn_cols[1]:
        if st.button("About Us", key="about_btn"):
            st.session_state.show_about_us_popup = True
            st.session_state.show_contact_popup = False # Ensure only one is open
    with btn_cols[3]:
        if st.button("Contact Us", key="contact_btn"):
            st.session_state.show_contact_popup = True
            st.session_state.show_about_us_popup = False # Ensure only one is open

    st.markdown("---") # Visual separator before the popup area

    # --- ABOUT US POPUP ---
    if st.session_state.show_about_us_popup:
        # Use st.container to create a clearly bounded dialog box below the buttons
        with st.container(border=True):
            col_content, col_close = st.columns([10, 1])
            
            with col_content:
                st.markdown("### About Us")
                st.markdown("""
                    We are a Chandigarh, Punjab based team of **machine learning enthusiasts** dedicated to building
                    practical AI that solves real business problems. Our mission is simple: **serve large organizations**
                    with **robust models**, **clean engineering**, and **fast, insightful dashboards** that make decisions easier.
                    If you value speed, accuracy, and thoughtfully designed tools, you'll feel right at home with our work.
                """)
            
            with col_close:
                st.markdown("<div style='height:20px;'></div>", unsafe_allow_html=True) # Spacer for alignment
                # THIS IS THE FUNCTIONAL CLOSE BUTTON
                if st.button("✕", key="about_close_final", help="Close About Us Dialog"):
                    st.session_state.show_about_us_popup = False
                    st.rerun() # Force refresh to hide the container

    # --- CONTACT US POPUP ---
    if st.session_state.show_contact_popup:
        # Use st.container to create a clearly bounded dialog box below the buttons
        with st.container(border=True):
            col_content, col_close = st.columns([10, 1])
            
            with col_content:
                st.markdown("### Contact Us")
                st.markdown("Email")
                st.markdown("**23BCA10154@cuchd.in**")
                st.markdown("**23BCA10096@cuchd.in**")
                st.markdown("Phone")
                st.markdown("**7562685612**")
            
            with col_close:
                st.markdown("<div style='height:20px;'></div>", unsafe_allow_html=True) # Spacer for alignment
                # THIS IS THE FUNCTIONAL CLOSE BUTTON
                if st.button("✕", key="contact_close_final", help="Close Contact Us Dialog"):
                    st.session_state.show_contact_popup = False
                    st.rerun() # Force refresh to hide the container

# =========================================================================
# === SECTION 1: DASHBOARD (ABOUT FRAUD + RECENT TRANSACTIONS/GRAPHS) ===
# =========================================================================
with tab1:
    st.subheader("📊 Dashboard")
    st.markdown("Overview of predicted risk patterns in the latest analyzed dataset.")
    
    # --- MOCK DATA FOR DEMO ---
    if 'mock_df' not in st.session_state:
        # Create a small mock dataset to display "Recent Fraud" if no file is uploaded yet
        st.session_state.mock_df = pd.DataFrame({
            'transaction_id': [9001, 9002, 9003, 9004, 9005, 9006, 9007, 9008, 9009, 9010],
            'timestamp': ['14:30', '02:15', '11:00', '23:45', '09:00', '18:20', '05:10', '13:05', '22:30', '07:40'],
            'amount': [1200.50, 89.99, 450.00, 3100.25, 55.00, 780.75, 15.25, 980.00, 2100.00, 130.40],
            'merchant_category': ['Electronics', 'Gas Station', 'Supermarket', 'Online Service', 'Restaurant', 'Travel', 'Restaurant', 'Clothing', 'Online Service', 'Supermarket'],
            'risk_status': ['✅ SAFE', '🚨 FRAUD', '✅ SAFE', '🚨 FRAUD', '✅ SAFE', '✅ SAFE', '🚨 FRAUD', '✅ SAFE', '🚨 FRAUD', '✅ SAFE'],
            'fraud_prob': [0.12, 0.95, 0.05, 0.88, 0.02, 0.08, 0.91, 0.10, 0.80, 0.06]
        })
    
    st.markdown("#### 🔍 Recent Transaction Summary")
    
    # Use the first 10 records of the last uploaded data or mock data
    display_df = st.session_state.get('last_analyzed_df', st.session_state.mock_df)
    
    # Apply a simplified styling for the recent transactions
    def style_recent_rows(row):
        return ['background-color: #ffcccc; color: black'] * len(row) if '🚨 FRAUD' in row.get('Risk Status', row.get('risk_status')) else [''] * len(row)
    
    st.dataframe(
        display_df.head(10).style.apply(style_recent_rows, axis=1),
        use_container_width=True
    )
    
    # --- Display Graphs (reusing logic from Section 3 if data exists) ---
    if 'full_df' in st.session_state:
        full_df = st.session_state.full_df
        
        st.markdown("#### 📈 Dashboard Visualizations (Based on Last Upload)")
        
        total_transactions = len(full_df)
        fraud_predicted = full_df["Prediction"].sum()
        fraud_rate = (fraud_predicted / total_transactions) * 100 if total_transactions > 0 else 0
        safe_transactions = total_transactions - fraud_predicted
        
        col_kpi_1, col_kpi_2, col_kpi_3, col_kpi_4 = st.columns(4)

        with col_kpi_1:
            st.metric(label="Total Analyzed", value=f"{total_transactions:,}")
        with col_kpi_2:
            st.markdown(f'<div style="border: 2px solid #FF4B4B; padding: 10px; border-radius: 8px; background-color: #ffeaea;">'
                        f'  <p style="margin: 0; font-size: 14px; color: #FF4B4B;">Predicted Fraud Cases</p>'
                        f'  <h3 style="margin: 0; color: #FF4B4B; font-size: 24px;">{fraud_predicted:,}</h3>'
                        f'  <p style="margin: 0; font-size: 10px; color: #FF4B4B;">High Risk</p>'
                        f'</div>', unsafe_allow_html=True)
        with col_kpi_3:
            st.metric(label="Predicted Safe Cases", value=f"{safe_transactions:,}")
        with col_kpi_4:
            st.metric(label="Predicted Fraud Rate", value=f"{fraud_rate:.2f} %", delta_color="off")
        
        # Display the prediction distribution chart
        st.markdown("---")
        st.markdown("#### Distribution Chart")
        pie_raw = full_df["Prediction"].value_counts()
        # Force order: Fraud first (red), Safe second (green)
        labels = ['Fraud (1)', 'Safe (0)']
        values = [pie_raw.get(1, 0), pie_raw.get(0, 0)]
        fig, ax = plt.subplots(figsize=(6, 6))
        colors = ["#FF4B4B", "#00cc96"]
        ax.pie(
            values,
            labels=labels,
            autopct=lambda p: '{:.1f}%\n({:,.0f})'.format(p, (p/100)*sum(values)),
            startangle=90,
            colors=colors,
            wedgeprops=dict(width=0.4),
            pctdistance=0.8,
            textprops={'fontsize': 12, 'color': 'black'}
        )
        ax.set_title("Fraud vs. Safe Transactions Count", fontsize=14)
        ax.axis("equal")
        centre_circle = plt.Circle((0,0),0.70,fc='white')
        fig.gca().add_artist(centre_circle)
        st.pyplot(fig)


# =========================================================================
# === SECTION 2: MANUAL CHECK (SINGLE TRANSACTION INPUT) ===
# =========================================================================
with tab2:
    st.subheader("📝 Check Your Transaction")
    st.markdown("Enter the details of a single transaction to get an instant fraud risk assessment.")
    
    with st.form("single_transaction_form", clear_on_submit=False):
        st.markdown("##### Transaction Details")
        
        # Map merchant names to IDs expected by the model
        merchant_name_to_id = {
            "Electronics": 1,
            "Gas Station": 2,
            "Supermarket": 3,
            "Online Service": 4,
            "Restaurant": 5,
            "Travel": 6,
            "Clothing": 7,
        }
        merchant_names = list(merchant_name_to_id.keys())

        col_form_1, col_form_2 = st.columns(2)
        
        with col_form_1:
            transaction_time = st.slider(
                "Transaction Time (Hour of Day 0-23)", 
                min_value=0, max_value=23, value=12, step=1,
                help="The hour of the transaction (e.g., 12 for 12:00 PM)."
            )
            customer_age = st.number_input(
                "Customer Age (Years)", 
                min_value=18, max_value=100, value=30, step=1
            )
        
        with col_form_2:
            transaction_amount = st.number_input(
                "Transaction Amount (Monetary Value)", 
                min_value=0.01, value=500.00, step=10.00, format="%.2f"
            )
            merchant_name = st.selectbox(
                "Merchant Category",
                options=merchant_names,
                help="Choose a merchant category by name. It will be mapped to the model's expected ID."
            )

        # Additional features required by the trained model
        col_form_3, col_form_4, col_form_5 = st.columns(3)
        with col_form_3:
            card_present_label = st.selectbox(
                "Card Present",
                options=["Yes", "No"],
                help="Was the physical card present during the transaction?"
            )
        with col_form_4:
            channel = st.selectbox(
                "Transaction Channel",
                options=["Online", "In-Store", "Mobile"],
                help="Where the transaction took place."
            )
        with col_form_5:
            device_type = st.selectbox(
                "Device Type",
                options=["Desktop", "Mobile", "Tablet"],
                help="Primary device used for the transaction."
            )
        
        submit_button = st.form_submit_button("Analyze Transaction Risk", use_container_width=True)
        
        if submit_button:
            # Map UI selections to model-expected values
            merchant_category = merchant_name_to_id[merchant_name]
            card_present = 1 if card_present_label == "Yes" else 0

            # Create a DataFrame for prediction (matching the expected feature names)
            input_data = pd.DataFrame({
                'transaction_time': [transaction_time],
                'customer_age': [customer_age],
                'transaction_amount': [transaction_amount],
                'merchant_category': [merchant_category],
                'card_present': [card_present],
                'channel': [channel],
                'device_type': [device_type],
            })
            
            # Store in session state for display
            st.session_state.single_transaction_data = {
                'transaction_time': transaction_time,
                'customer_age': customer_age,
                'transaction_amount': transaction_amount,
                'merchant_category': merchant_category,
                'merchant_name': merchant_name,
                'card_present': card_present,
                'channel': channel,
                'device_type': device_type,
                'input_data': input_data
            }
            st.session_state.single_transaction_submitted = True

    # Display results after form submission (outside form context)
    if st.session_state.get('single_transaction_submitted', False):
        # Get stored values
        trans_data = st.session_state.single_transaction_data
        input_data = trans_data['input_data']
        
        # Run prediction
        results, error = predict_fraud(input_data)
        
        if error:
            st.error(error)
        elif results is not None:
            prediction = results.iloc[0]['Prediction']
            probability = results.iloc[0]['Fraud Probability']
            
            st.markdown("---")
            st.markdown("#### 🎯 Prediction Result")
            badge_class = 'badge-fraud' if prediction == 1 else 'badge-safe'
            status_text = '🚨 HIGH RISK: FRAUD DETECTED' if prediction == 1 else '✅ LOW RISK: TRANSACTION IS SAFE'
            color_value = '#FF4B4B' if prediction == 1 else '#00cc96'
            popup_html = f"""
            <div class='result-popup'>
                <span class='result-badge {badge_class}'>{status_text}</span>
                <div style='margin-top:10px'>
                    <strong>Fraud Probability:</strong>
                    <span style='font-size: 20px; color: {color_value}; margin-left:6px;'>{probability:.4f}</span>
                </div>
            </div>
            """
            st.markdown(popup_html, unsafe_allow_html=True)
            
            st.info(f"The model predicted the transaction is: *{'Fraud' if prediction == 1 else 'Safe'}*.")
            
            # Display transaction details summary
            st.markdown("---")
            st.markdown("#### 📋 Transaction Details Analyzed")
            col_detail_1, col_detail_2 = st.columns(2)
            with col_detail_1:
                st.write(f"**Transaction Time:** {trans_data['transaction_time']}:00")
                st.write(f"**Customer Age:** {trans_data['customer_age']} years")
            with col_detail_2:
                st.write(f"**Transaction Amount:** ${trans_data['transaction_amount']:.2f}")
                st.write(f"**Merchant Category:** {trans_data.get('merchant_name', trans_data['merchant_category'])}")
            col_detail_3, col_detail_4, col_detail_5 = st.columns(3)
            with col_detail_3:
                st.write(f"**Card Present:** {'Yes' if trans_data['card_present'] == 1 else 'No'}")
            with col_detail_4:
                st.write(f"**Channel:** {trans_data['channel']}")
            with col_detail_5:
                st.write(f"**Device Type:** {trans_data['device_type']}")
            
            # Reset flag after display (optional - comment out if you want results to persist)
            # st.session_state.single_transaction_submitted = False


# =========================================================================
# === SECTION 3: BATCH CHECK (CSV UPLOAD) ===
# =========================================================================
with tab3:
    st.subheader("📂 Check Your Transaction Dataset")
    st.markdown("Upload a large CSV file to analyze a batch of transactions and view aggregate results.")

    uploaded_file = st.file_uploader(
        "📁 Upload your CSV file here",
        type=["csv"],
        key="batch_uploader",
        help="The CSV must contain features expected by the model (transaction_time, transaction_amount, customer_age, merchant_category)."
    )

    if uploaded_file is None:
        st.info("👈 Please upload a CSV file to begin batch analysis.")
    else:
        # --- PROCESSING WITH LOADING ANIMATION ---
        with st.spinner('Analyzing transactions...'):
            st.write("Hang tight! Your data is being cleaned, features are being engineered, and the model is making predictions.")
            
            # Load and prepare data
            try:
                data = pd.read_csv(uploaded_file)
                
                # --- DITTO SAME MODEL LOGIC EXECUTION ---
                results_df, error = predict_fraud(data)
                
                if error:
                    st.error(error)
                    st.session_state.last_analyzed_df = pd.DataFrame()
                    st.session_state.full_df = pd.DataFrame()
                else:
                    # Prepare final output dataframe
                    full_df = data.copy()
                    full_df['Prediction'] = results_df['Prediction']
                    full_df['Fraud Probability'] = results_df['Fraud Probability']
                    full_df['Risk Status'] = full_df['Prediction'].apply(lambda x: '🚨 FRAUD' if x == 1 else '✅ SAFE')
                    
                    st.session_state.full_df = full_df
                    # Update the dashboard view data
                    st.session_state.last_analyzed_df = full_df.copy().drop(columns=['Prediction', 'Fraud Probability'], errors='ignore')
                    
                    st.success("✅ Batch prediction model executed successfully!")
                    # Slide-in summary popup
                    popup_html = f"""
                    <div class='result-popup' style='color:#111827;'>
                        <span class='result-badge badge-safe'>Batch Analysis Complete</span>
                        <div style='margin-top:10px'>
                            Processed <strong style='color:#111827;'>{len(full_df):,}</strong> transactions.
                        </div>
                    </div>
                    """
                    st.markdown(popup_html, unsafe_allow_html=True)

                    # --- Display Results ---
                    st.markdown("---")
                    st.subheader("📝 Analysis Summary")

                    total_transactions = len(full_df)
                    fraud_predicted = full_df["Prediction"].sum()
                    safe_transactions = total_transactions - fraud_predicted
                    fraud_rate = (fraud_predicted / total_transactions) * 100 if total_transactions > 0 else 0

                    col_summary_1, col_summary_2 = st.columns(2)
                    with col_summary_1:
                        st.metric(label="Total Transactions Analyzed", value=f"{total_transactions:,}")
                    with col_summary_2:
                        st.metric(label="Total Predicted Fraud Cases", value=f"{fraud_predicted:,}", delta=f"{fraud_rate:.2f}% of total", delta_color="inverse")
                    
                    # --- DETAILED DATA DISPLAY & DOWNLOAD ---
                    
                    st.markdown("---")
                    st.subheader("📈 Prediction Distribution and Data Details")

                    # Use columns to display chart and download button side-by-side
                    col_chart, col_data = st.columns([1, 1])

                    with col_chart:
                        st.markdown("#### Prediction Class Distribution")
                        # Prediction Distribution Pie Chart (Kept DITTO SAME)
                        pie_raw = full_df["Prediction"].value_counts()
                        labels = ['Fraud (1)', 'Safe (0)']
                        values = [pie_raw.get(1, 0), pie_raw.get(0, 0)]
                        fig, ax = plt.subplots(figsize=(5, 5))
                        colors = ["#FF4B4B", "#00cc96"]
                        ax.pie(
                            values,
                            labels=labels,
                            autopct=lambda p: '{:.1f}%\n({:,.0f})'.format(p, (p/100)*sum(values)),
                            startangle=90,
                            colors=colors,
                            wedgeprops=dict(width=0.4),
                            pctdistance=0.8,
                            textprops={'fontsize': 10, 'color': 'black'}
                        )
                        ax.axis("equal")
                        centre_circle = plt.Circle((0,0),0.70,fc='white')
                        fig.gca().add_artist(centre_circle)
                        st.pyplot(fig)
                    
                    with col_data:
                        st.markdown("#### Download Results")
                        st.markdown("The table below shows the full dataset with added *Prediction* and *Fraud Probability* columns.")
                        # Download Button
                        csv = full_df.to_csv(index=False).encode('utf-8')
                        st.download_button(
                            label="📥 Download Full Prediction Results (CSV)",
                            data=csv,
                            file_name="fraud_predictions_analyzed.csv",
                            mime="text/csv",
                            key='batch_download_csv',
                            help="Download the original data file with added Prediction and Fraud Probability columns."
                        )
                        st.markdown("---")
                        
                        # ROC Curve (Reusing logic for visual confirmation)
                        st.markdown("#### ROC Curve")
                        try:
                            y_true = np.where(full_df["Prediction"] == 1, 1, 0)
                            fpr, tpr, _ = roc_curve(y_true, full_df["Fraud Probability"])
                            roc_auc = auc(fpr, tpr)
                        except ValueError:
                             fpr, tpr, roc_auc = [0, 1], [0, 1], 0.5 

                        fig_roc, ax_roc = plt.subplots(figsize=(5, 5))
                        ax_roc.plot(fpr, tpr, color='#00cc96', linewidth=3, label=f'ROC Curve (AUC = {roc_auc:.4f})')
                        ax_roc.plot([0, 1], [0, 1], color='#FF4B4B', linestyle='--', label='Random Guess')
                        ax_roc.set_xlabel("False Positive Rate", fontsize=10)
                        ax_roc.set_ylabel("True Positive Rate", fontsize=10)
                        ax_roc.legend(loc="lower right")
                        ax_roc.grid(True, linestyle=':', alpha=0.6)
                        st.pyplot(fig_roc)

                    # --- Display Dataframes using expanders ---
                    st.markdown("---")
                    st.markdown("##### Detailed Transaction View")
                    def highlight_fraud_rows(row):
                        """Applies a style to the whole row if 'Risk Status' is '🚨 FRAUD'."""
                        if row['Risk Status'] == '🚨 FRAUD':
                            return ['background-color: #ffcccc; color: black; font-weight: bold'] * len(row)
                        return [''] * len(row)

                    with st.expander("Show Detailed Results (Fraud Highlighted)", expanded=False):
                        styled_df = full_df.style.apply(highlight_fraud_rows, axis=1)
                        st.dataframe(styled_df, use_container_width=True)


            except Exception as e:
                st.error(f"🚫 An unexpected error occurred during processing: {str(e)}")
                st.warning("Please check that your uploaded CSV file has the necessary columns and valid numeric data.")