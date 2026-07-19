"""
CardioPredict AI — Heart Disease Risk Assessment
------------------------------------------------------------------
A calm, spacious, premium-healthcare-website redesign.
The ML prediction logic (model loading, scaler loading, feature
order, prediction call) is UNCHANGED from the original application.
"""

import streamlit as st
import pickle


st.set_page_config(
    page_title="CardioPredict AI | Heart Health Assessment",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded",
)



def inject_custom_css():
    st.markdown(
        """
        <style>
        :root {
            --ink:        #0F1B2D;
            --ink-soft:   #5B6B82;
            --blue:       #0B5ED7;
            --blue-deep:  #08306B;
            --red:        #E63946;
            --line:       #ECF1F7;
            --paper:      #FFFFFF;
        }

        html, body, [class*="css"] {
            font-family: -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        }

        .stApp { background-color: #FBFCFE; }

        /* Constrain content to a comfortable reading width */
        .block-container {
            max-width: 980px;
            padding-top: 1.5rem;
            padding-bottom: 4rem;
        }

        h1, h2, h3 { color: var(--ink); letter-spacing: -0.01em; }
        p, label, .stMarkdown { color: var(--ink); }

        /* ---------- Hero ---------- */
        .hero {
            position: relative;
            border-radius: 24px;
            padding: 72px 56px;
            margin-bottom: 56px;
            background:
                linear-gradient(120deg, rgba(8,48,107,0.92) 0%, rgba(11,94,215,0.88) 100%),
                url('https://images.unsplash.com/photo-1628595351029-c2bf17511435?auto=format&fit=crop&w=1600&q=80');
            background-size: cover;
            background-position: center;
            box-shadow: 0 20px 45px rgba(8, 48, 107, 0.18);
            text-align: center;
        }
        .hero-eyebrow {
            color: #BFDBFE;
            font-size: 0.8rem;
            font-weight: 600;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            margin-bottom: 14px;
        }
        .hero-title {
            color: #FFFFFF;
            font-size: 2.6rem;
            font-weight: 700;
            line-height: 1.15;
            margin-bottom: 14px;
        }
        .hero-subtitle {
            color: #E3ECFB;
            font-size: 1.05rem;
            max-width: 560px;
            margin: 0 auto;
            line-height: 1.6;
        }

        /* ---------- Section spacing ---------- */
        .section-gap { margin-top: 48px; }

        .section-label {
            color: var(--blue-deep);
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            margin-bottom: 2px;
        }
        .section-title {
            color: var(--ink);
            font-size: 1.4rem;
            font-weight: 700;
            margin-bottom: 22px;
        }

        /* ---------- Card ---------- */
        .card {
            background: var(--paper);
            border-radius: 20px;
            padding: 40px 44px;
            box-shadow: 0 4px 24px rgba(15, 27, 45, 0.05);
            margin-bottom: 40px;
        }

        /* Even spacing between Streamlit widgets inside cards */
        div[data-testid="stVerticalBlock"] > div[data-testid="stVerticalBlockBorderWrapper"] {
            margin-bottom: 0;
        }
        .stNumberInput, .stSelectbox, .stRadio { margin-bottom: 6px; }

        /* ---------- Predict button ---------- */
        .predict-wrap {
            display: flex;
            justify-content: center;
            margin: 56px 0;
        }
        div.stButton > button {
            background: var(--red);
            color: white;
            font-size: 1.05rem;
            font-weight: 600;
            padding: 16px 56px;
            border-radius: 14px;
            border: none;
            box-shadow: 0 10px 24px rgba(230, 57, 70, 0.28);
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }
        div.stButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 14px 28px rgba(230, 57, 70, 0.36);
        }

        /* ---------- Result card ---------- */
        .result-card {
            border-radius: 20px;
            padding: 40px 44px;
            text-align: center;
            margin-top: 8px;
        }
        .result-low  { background: #F0FAF3; border: 1px solid #B9E8C7; }
        .result-high { background: #FDF1F1; border: 1px solid #F3C4C8; }
        .result-headline {
            font-size: 1.5rem;
            font-weight: 700;
            margin-bottom: 6px;
        }
        .result-low .result-headline  { color: #1A7A3E; }
        .result-high .result-headline { color: #B3222D; }
        .result-detail { color: var(--ink-soft); font-size: 0.95rem; }

        /* ---------- Footer ---------- */
        .app-footer {
            text-align: center;
            color: #9AA6B8;
            font-size: 0.82rem;
            padding-top: 28px;
            margin-top: 40px;
            border-top: 1px solid var(--line);
        }

        /* Sidebar tidy-up */
        section[data-testid="stSidebar"] .block-container { padding-top: 2rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )



def render_hero():
    st.markdown(
        """
        <div class="hero">
            <div class="hero-eyebrow">AI-Assisted Screening</div>
            <div class="hero-title">Know Your Heart Health<br>in Under a Minute</div>
            <div class="hero-subtitle">
                Answer a few simple questions about your health and get an
                instant, AI-generated indication of your heart disease risk.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )



def render_sidebar():
    with st.sidebar:
        st.markdown("### ❤️ CardioPredict AI")
        st.caption("Heart health screening, simplified.")
        st.write("")

        with st.expander("ℹ️ About this app"):
            st.write(
                "CardioPredict AI uses a trained K-Nearest Neighbors (KNN) "
                "model to estimate heart disease risk from common clinical "
                "measurements."
            )

        with st.expander("📋 How it works"):
            st.write(
                "1. Fill in the three sections of the form.\n"
                "2. Open a field's help icon if a term is unfamiliar.\n"
                "3. Select **Get My Result**.\n"
                "4. Review your result and share it with your doctor."
            )

        with st.expander("⚠️ Disclaimer"):
            st.write(
                "This tool does not provide medical diagnoses. It is for "
                "educational use only — always consult a qualified healthcare "
                "professional about your heart health."
            )



@st.cache_resource
def load_artifacts():
    model = pickle.load(open("model_knn.save", "rb"))
    scaler = pickle.load(open("scaler_knn.save", "rb"))
    return model, scaler



def section_header(label, title):
    st.markdown(f'<div class="section-label">{label}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)


def personal_information_section():
    st.markdown('<div class="card">', unsafe_allow_html=True)
    section_header("Step 1", "🧑 Personal Information")

    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input(
            "Age", min_value=1, max_value=120, value=45, step=1,
            help="Your age in years.",
        )
    with col2:
        sex_label = st.radio("Sex", ["Male", "Female"], horizontal=True)

    st.markdown("</div>", unsafe_allow_html=True)
    return age, sex_label


def medical_measurements_section():
    st.markdown('<div class="card">', unsafe_allow_html=True)
    section_header("Step 2", "🩺 Medical Measurements")

    col1, col2 = st.columns(2)
    with col1:
        trestbps = st.number_input(
            "Resting blood pressure (mm Hg)", min_value=60, max_value=250, value=120,
            help="Your blood pressure measured while at rest.",
        )
        thalach = st.number_input(
            "Highest heart rate reached", min_value=60, max_value=220, value=150,
            help="The highest heart rate you reached during exercise testing.",
        )
    with col2:
        chol = st.number_input(
            "Cholesterol (mg/dl)", min_value=100, max_value=600, value=200,
            help="Total cholesterol level from a blood test.",
        )
        oldpeak = st.number_input(
            "ST depression (Oldpeak)", min_value=0.0, max_value=10.0, value=1.0, step=0.1,
            help="A value from your exercise ECG report — ask your doctor if unsure.",
        )

    st.markdown("</div>", unsafe_allow_html=True)
    return trestbps, chol, thalach, oldpeak


def test_results_section():
    st.markdown('<div class="card">', unsafe_allow_html=True)
    section_header("Step 3", "🧪 Test Results")

    col1, col2 = st.columns(2)
    with col1:
        cp_label = st.selectbox(
            "Chest pain type",
            ["Typical angina", "Atypical angina", "Non-anginal pain", "Asymptomatic"],
            help="The type of chest pain you typically experience.",
        )
        fbs_label = st.radio(
            "Fasting blood sugar over 120 mg/dl?", ["No", "Yes"], horizontal=True,
        )
        restecg_label = st.selectbox(
            "Resting ECG result",
            ["Normal", "ST-T wave abnormality", "Left ventricular hypertrophy"],
        )

    with col2:
        exang_label = st.radio(
            "Chest pain during exercise?", ["No", "Yes"], horizontal=True,
        )
        slope_label = st.selectbox(
            "ST segment slope during exercise",
            ["Upsloping", "Flat", "Downsloping"],
        )
        ca = st.selectbox(
            "Major vessels shown on fluoroscopy", [0, 1, 2, 3, 4],
        )
        thal_label = st.selectbox(
            "Thalassemia test result",
            ["Normal", "Fixed defect", "Reversible defect"],
        )

    st.markdown("</div>", unsafe_allow_html=True)
    return cp_label, fbs_label, restecg_label, exang_label, slope_label, ca, thal_label



def render_result(prediction):
    if prediction == 0:
        st.markdown(
            """
            <div class="result-card result-low">
                <div class="result-headline">✅ Low Risk</div>
                <div class="result-detail">
                    The model did not detect strong indicators of heart disease
                    in the information provided.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div class="result-card result-high">
                <div class="result-headline">🚨 High Risk</div>
                <div class="result-detail">
                    The model detected indicators associated with heart disease.
                    Please consult a doctor for a full evaluation.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.caption(
        "This result is generated by a statistical model and is not a medical "
        "diagnosis. Always consult a cardiologist or physician for an accurate "
        "clinical assessment."
    )



def render_footer():
    st.markdown(
        """
        <div class="app-footer">
            This application is for educational purposes only and does not
            replace professional medical advice.
        </div>
        """,
        unsafe_allow_html=True,
    )



def main():
    inject_custom_css()
    render_sidebar()
    render_hero()

    age, sex_label = personal_information_section()
    trestbps, chol, thalach, oldpeak = medical_measurements_section()
    cp_label, fbs_label, restecg_label, exang_label, slope_label, ca, thal_label = test_results_section()

    
    sex = 1 if sex_label == "Male" else 0
    cp = ["Typical angina", "Atypical angina", "Non-anginal pain", "Asymptomatic"].index(cp_label)
    fbs = 1 if fbs_label == "Yes" else 0
    restecg = ["Normal", "ST-T wave abnormality", "Left ventricular hypertrophy"].index(restecg_label)
    exang = 1 if exang_label == "Yes" else 0
    slope = ["Upsloping", "Flat", "Downsloping"].index(slope_label)
    thal = ["Normal", "Fixed defect", "Reversible defect"].index(thal_label)

  
    features = [age, sex, cp, trestbps, chol, fbs, restecg,
                thalach, exang, oldpeak, slope, ca, thal]

    st.markdown('<div class="predict-wrap">', unsafe_allow_html=True)
    predict_clicked = st.button("Get My Result")
    st.markdown("</div>", unsafe_allow_html=True)

    if predict_clicked:
        model, scaler = load_artifacts()
        prediction = model.predict(scaler.transform([features]))
        render_result(prediction[0])

    render_footer()


if __name__ == "__main__":
    main()

