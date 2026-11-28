import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
from pathlib import Path

MODEL_FEATURES = (
    "Age",
    "Gender",
    "Education_Level",
    "Log_Income",
    "Income_std",
    "Income_stability",
    "Joining_Designation",
    "Grade_Change",
    "Grade_Improved",
    "Log_Business",
    "Total_Business_max",
    "Total_Business_sum",
    "Quarterly_Rating_mean",
    "Quarterly_Rating_max",
    "Tenure_months",
    "High_Performer",
    "Rating_improved",
    "Age_group",
    "Rating_Category",
)
TRAINING_BUSINESS_MEAN_MIN = -197932.85714285713
TRAINING_BUSINESS_MEAN_MAX = 3972127.5
TRAINING_BUSINESS_MAX_MIN = -101180.0
TRAINING_BUSINESS_MAX_MAX = 33747720.0
TRAINING_BUSINESS_SUM_MIN = -1385530.0
TRAINING_BUSINESS_SUM_MAX = 95331060.0
TRAINING_INCOME_STABILITY_MEDIAN = 54235.0
TRAINING_BUSINESS_SUM_MEDIAN = 817680.0

st.set_page_config(
    page_title="Ola Driver Churn Intelligence",
    page_icon="🚕",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        color-scheme: dark;
        --canvas: #0B0F19;
        --sidebar: #111827;
        --card: #1E293B;
        --border: #334155;
        --muted: #94A3B8;
        --text: #F8FAFC;
        --lime: #84CC16;
        --emerald: #10B981;
        --amber: #F59E0B;
        --crimson: #EF4444;
    }
    html, body, [class*="css"] {
        font-family: "Inter", "Plus Jakarta Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }
    .stApp, [data-testid="stAppViewContainer"] {
        background: var(--canvas);
        color: var(--text);
    }
    [data-testid="stHeader"] {
        background: rgba(11, 15, 25, 0.88);
    }
    [data-testid="stSidebar"] {
        background: var(--sidebar);
        border-right: 1px solid var(--border);
    }
    [data-testid="stSidebar"] > div:first-child {
        background: var(--sidebar);
    }
    .block-container {
        max-width: 1440px;
        padding-top: 2.2rem;
        padding-bottom: 2rem;
    }
    h1, h2, h3, p, label, [data-testid="stMarkdownContainer"] {
        color: var(--text);
    }
    [data-testid="stCaptionContainer"], [data-testid="stWidgetLabel"] p {
        color: var(--muted);
    }
    [data-testid="stSidebar"] [data-testid="stExpander"] {
        background: rgba(30, 41, 59, 0.58);
        border: 1px solid var(--border);
        border-radius: 14px;
        margin: 0.5rem 0;
    }
    [data-testid="stSidebar"] [data-testid="stExpander"] summary {
        color: var(--text);
        font-weight: 650;
    }
    [data-testid="stSidebar"] [data-testid="stExpander"] details {
        border: 0;
    }
    [data-testid="stSlider"] [role="slider"] {
        background: var(--lime);
        border-color: var(--lime);
    }
    [data-testid="stSlider"] [data-testid="stThumbValue"] {
        color: var(--lime);
    }
    [data-baseweb="select"] > div, [data-baseweb="input"] > div {
        background: #0B1220;
        border-color: var(--border);
        border-radius: 10px;
        color: var(--text);
    }
    .hero-card {
        position: relative;
        overflow: hidden;
        background: radial-gradient(ellipse at 92% 10%, rgba(132, 204, 22, 0.16), transparent 34%), linear-gradient(135deg, #111827 0%, #172338 100%);
        padding: 30px 34px;
        border: 1px solid var(--border);
        border-radius: 22px;
        color: var(--text);
        box-shadow: 0 18px 50px rgba(0, 0, 0, 0.22);
        margin-bottom: 22px;
    }
    .hero-badge {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 6px 11px;
        border: 1px solid rgba(132, 204, 22, 0.34);
        border-radius: 999px;
        background: rgba(132, 204, 22, 0.1);
        color: #BEF264;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.11em;
        text-transform: uppercase;
        margin-bottom: 13px;
    }
    .hero-card h1 {
        margin: 0 0 8px;
        color: var(--text);
        font-size: clamp(1.7rem, 3vw, 2.35rem);
        line-height: 1.2;
        font-weight: 750;
        letter-spacing: -0.035em;
    }
    .hero-card p {
        max-width: 760px;
        margin: 0;
        color: #AAB8CC;
        font-size: 0.98rem;
        line-height: 1.6;
    }
    .metric-card {
        position: relative;
        overflow: hidden;
        background: linear-gradient(145deg, rgba(30, 41, 59, 0.96), rgba(17, 24, 39, 0.92));
        padding: 20px 22px;
        border-radius: 17px;
        border: 1px solid var(--border);
        box-shadow: 0 12px 30px rgba(0, 0, 0, 0.16);
        margin-bottom: 12px;
        min-height: 112px;
    }
    .metric-card::before {
        position: absolute;
        top: 0;
        left: 18px;
        right: 18px;
        height: 2px;
        content: "";
        background: linear-gradient(90deg, var(--lime), rgba(16, 185, 129, 0.12));
    }
    .metric-card .title {
        color: var(--muted);
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        margin-bottom: 13px;
    }
    .metric-card .value {
        color: var(--text);
        font-size: 1.75rem;
        line-height: 1;
        font-weight: 750;
        font-variant-numeric: tabular-nums;
        letter-spacing: -0.035em;
    }
    .prediction-card {
        padding: 20px 22px;
        border-radius: 18px;
        border: 1px solid var(--border);
        box-shadow: 0 14px 32px rgba(0, 0, 0, 0.18);
        margin: 8px 0 20px;
    }
    .risk-low {
        border-color: rgba(16, 185, 129, 0.55);
        background: linear-gradient(110deg, rgba(16, 185, 129, 0.14), rgba(30, 41, 59, 0.92) 72%);
    }
    .risk-medium {
        border-color: rgba(245, 158, 11, 0.58);
        background: linear-gradient(110deg, rgba(245, 158, 11, 0.14), rgba(30, 41, 59, 0.92) 72%);
    }
    .risk-high {
        border-color: rgba(239, 68, 68, 0.62);
        background: linear-gradient(110deg, rgba(239, 68, 68, 0.16), rgba(30, 41, 59, 0.92) 72%);
    }
    .prediction-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 12px;
    }
    .prediction-item {
        padding: 7px 12px;
        border-left: 1px solid rgba(148, 163, 184, 0.22);
    }
    .prediction-item:first-child {
        border-left: 0;
        padding-left: 0;
    }
    .prediction-label {
        display: block;
        margin-bottom: 8px;
        color: var(--muted);
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 0.1em;
        text-transform: uppercase;
    }
    .prediction-value {
        color: var(--text);
        font-size: 1.2rem;
        font-weight: 750;
        font-variant-numeric: tabular-nums;
    }
    .section-card {
        background: var(--card);
        padding: 18px 20px;
        border-radius: 16px;
        border: 1px solid var(--border);
        box-shadow: 0 10px 26px rgba(0, 0, 0, 0.14);
        margin-bottom: 14px;
        color: var(--text);
    }
    .insight-card {
        height: 100%;
        padding: 18px 19px;
        border-radius: 16px;
        border: 1px solid var(--border);
        background: linear-gradient(150deg, rgba(30, 41, 59, 0.96), rgba(17, 24, 39, 0.94));
        box-shadow: 0 10px 26px rgba(0, 0, 0, 0.12);
        margin-bottom: 14px;
    }
    .insight-green {
        border-top: 2px solid var(--emerald);
    }
    .insight-orange {
        border-top: 2px solid var(--amber);
    }
    .insight-red {
        border-top: 2px solid var(--crimson);
    }
    .insight-blue {
        border-top: 2px solid #38BDF8;
    }
    .insight-title {
        font-size: 0.96rem;
        font-weight: 700;
        color: var(--text);
        margin-bottom: 12px;
    }
    .insight-body, .insight-body p {
        color: #CBD5E1;
        font-size: 0.88rem;
        line-height: 1.65;
        margin: 0;
    }
    .insight-body ul {
        margin: 0;
        padding-left: 18px;
    }
    .insight-body li {
        color: #CBD5E1;
        margin-bottom: 8px;
    }
    .stButton > button {
        width: 100%;
        background: linear-gradient(100deg, #84CC16, #10B981);
        color: #07110B;
        border: 0;
        border-radius: 999px;
        padding: 0.72rem 1rem;
        font-weight: 800;
        box-shadow: 0 7px 22px rgba(16, 185, 129, 0.2);
        transition: transform 160ms ease, box-shadow 160ms ease, filter 160ms ease;
    }
    .stButton > button:hover {
        color: #07110B;
        filter: brightness(1.08);
        transform: translateY(-1px);
        box-shadow: 0 10px 28px rgba(16, 185, 129, 0.35);
    }
    [data-testid="stPlotlyChart"] {
        padding: 8px;
        border: 1px solid var(--border);
        border-radius: 16px;
        background: rgba(30, 41, 59, 0.55);
    }
    [data-testid="stExpander"] {
        background: transparent;
        border-color: var(--border);
        border-radius: 14px;
    }
    hr {
        border-color: rgba(51, 65, 85, 0.75);
    }
    @media (max-width: 760px) {
        .hero-card {
            padding: 24px 22px;
        }
        .prediction-grid {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }
        .prediction-item:nth-child(3) {
            border-left: 0;
            padding-left: 0;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

@st.cache_resource
def load_model(model_path: str):
    return joblib.load(model_path)


model_path = Path(__file__).resolve().parent / "ola_churn_pipeline.pkl"
try:
    with st.spinner("Loading churn model..."):
        model = load_model(str(model_path))
except Exception as error:
    st.error(f"Model loading failed for {model_path}: {error}")
    st.stop()
if not hasattr(model, "feature_names_in_"):
    st.error("Model schema error: the model does not expose its trained feature names.")
    st.stop()
if tuple(model.feature_names_in_) != MODEL_FEATURES:
    st.error("Model schema error: the model feature names or order do not match this app.")
    st.stop()
if (
    not hasattr(model, "classes_")
    or set(model.classes_) != {0, 1}
    or not callable(getattr(model, "predict", None))
    or not callable(getattr(model, "predict_proba", None))
):
    st.error("Model target error: the loaded model must expose binary classes 0/1 and prediction probabilities.")
    st.stop()

st.markdown(
    """
    <div class="hero-card">
        <div class="hero-badge">●&nbsp; Retention intelligence</div>
        <h1>Ola Driver Churn Intelligence</h1>
        <p>Understand churn risk, prioritize outreach, and strengthen driver retention with actionable analytics.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.sidebar.markdown("## Driver Profile")
st.sidebar.caption("Set driver signals to assess retention risk.")
st.sidebar.info(
    "Gender and education are entered as the original numeric dataset codes. "
    "The notebook does not document their label meanings."
)

with st.sidebar:
    with st.expander("Demographics", expanded=True):
        age = st.slider("👤 Age", 21, 58, 33)
        gender_val = st.selectbox(
            "⚧ Gender code",
            [0, 1],
            help="Use the numeric code found in the source dataset.",
        )
        education_val = st.selectbox(
            "🎓 Education level code",
            [0, 1, 2],
            index=1,
            help="Use the numeric code found in the source dataset.",
        )
        tenure = st.slider("📅 Tenure (Months)", 0, 94, 17)
    with st.expander("Earnings", expanded=True):
        income_mean = st.number_input(
            "💰 Average Monthly Income",
            min_value=10747.0,
            max_value=188418.0,
            value=55285.0,
            step=1000.0,
            help="Average monthly income used by the notebook before log transformation.",
        )
        income_std = st.number_input(
            "📈 Monthly Income Standard Deviation",
            min_value=0.0,
            max_value=5563.884994487583,
            value=0.0,
            step=100.0,
            help="Use 0 when income did not vary across the driver's monthly records.",
        )
    with st.expander("Business & Ratings", expanded=True):
        joining_designation = st.selectbox("🏢 Joining Designation", [1, 2, 3, 4, 5], index=1)
        grade_at_joining = st.selectbox("Grade at Joining", [1, 2, 3, 4, 5], index=1)
        current_grade = st.selectbox(
            "Current Grade",
            list(range(grade_at_joining, min(grade_at_joining + 1, 5) + 1)),
        )
        total_business_mean = st.number_input(
            "Average Monthly Business Value",
            min_value=TRAINING_BUSINESS_MEAN_MIN,
            max_value=TRAINING_BUSINESS_MEAN_MAX,
            value=150624.4,
            step=10000.0,
            help="The notebook log-transforms this value using the minimum mean business value from its training dataset.",
        )
        total_business_max = st.number_input(
            "Maximum Monthly Business Value",
            min_value=TRAINING_BUSINESS_MAX_MIN,
            max_value=TRAINING_BUSINESS_MAX_MAX,
            value=484060.0,
            step=10000.0,
        )
        total_business_sum = st.number_input(
            "Total Business Value",
            min_value=TRAINING_BUSINESS_SUM_MIN,
            max_value=TRAINING_BUSINESS_SUM_MAX,
            value=817680.0,
            step=10000.0,
        )
        rating_mean = st.slider("⭐ Quarterly Rating Mean", 1.0, 4.0, 1.0)
        rating_max = st.slider("Quarterly Rating Maximum", 1.0, 4.0, 1.0)
        rating_last = st.slider("📈 Most Recent Quarterly Rating", 1.0, 4.0, 1.0)

    st.markdown("---")
    predict_clicked = st.button("Predict Churn", width="stretch")

if total_business_max < total_business_mean:
    st.sidebar.error("Maximum Monthly Business Value must be at least the average monthly value.")
    st.stop()
if rating_max < rating_mean or rating_last > rating_max:
    st.sidebar.error("Rating maximum must be at least the mean and most recent rating.")
    st.stop()

log_income = float(np.log1p(income_mean))
income_stability = float(income_mean / (income_std + 1))
log_business = float(np.log1p(total_business_mean - TRAINING_BUSINESS_MEAN_MIN + 1))
grade_change = current_grade - grade_at_joining
grade_improved = int(current_grade > grade_at_joining)
rating_improved_val = int(rating_last >= rating_mean)
high_performer = int(rating_mean >= 2.5)
age_group = 0 if age <= 30 else 1 if age <= 45 else 2
rating_category = 0 if rating_mean <= 1.5 else 1 if rating_mean <= 3 else 2

feature_values = {
    "Age": age,
    "Gender": gender_val,
    "Education_Level": education_val,
    "Log_Income": log_income,
    "Income_std": income_std,
    "Income_stability": income_stability,
    "Joining_Designation": joining_designation,
    "Grade_Change": grade_change,
    "Grade_Improved": grade_improved,
    "Log_Business": log_business,
    "Total_Business_max": total_business_max,
    "Total_Business_sum": total_business_sum,
    "Quarterly_Rating_mean": rating_mean,
    "Quarterly_Rating_max": rating_max,
    "Tenure_months": tenure,
    "High_Performer": high_performer,
    "Rating_improved": rating_improved_val,
    "Age_group": age_group,
    "Rating_Category": rating_category,
}

input_df = pd.DataFrame([feature_values])
input_df = input_df.loc[:, MODEL_FEATURES]

def get_feature_importance(model_obj, feature_names):
    """Extract feature importances from a trained pipeline when available."""
    if hasattr(model_obj, "feature_importances_"):
        importance = np.asarray(model_obj.feature_importances_, dtype=float)
    elif hasattr(model_obj, "named_steps"):
        estimator = next(reversed(model_obj.named_steps.values()), None)
        if estimator is None:
            return None
        if hasattr(estimator, "feature_importances_"):
            importance = np.asarray(estimator.feature_importances_, dtype=float)
        elif hasattr(estimator, "coef_"):
            coefficients = np.asarray(estimator.coef_, dtype=float)
            importance = np.mean(np.abs(coefficients), axis=0) if coefficients.ndim > 1 else np.abs(coefficients)
        else:
            return None
    else:
        return None

    if importance.ndim != 1 or len(importance) != len(feature_names) or not np.isfinite(importance).all():
        return None
    return importance


def get_risk_level(probability):
    if probability < 0.35:
        return "Low", "low"
    if probability < 0.65:
        return "Medium", "medium"
    return "High", "high"


def build_business_explanation(pred, prob, tenure, income_stability, rating_mean, rating_improved_val, total_business_sum):
    if pred == 1:
        overall = (
            f"The model classifies this profile as churn with an estimated churn probability of {prob:.1%}. "
            "The notes below are rule-based profile context, not an explanation of the model's internal decision."
        )
        positive_factors = []
        if rating_mean >= 2.5:
            positive_factors.append("The driver maintains an acceptable service rating level, which supports baseline retention potential.")
        if income_stability >= TRAINING_INCOME_STABILITY_MEDIAN:
            positive_factors.append("Income stability is moderate, suggesting a reasonable level of financial consistency.")
        if rating_improved_val == 1:
            positive_factors.append("Recent rating improvement indicates that the driver is showing progress in service quality.")
        if not positive_factors:
            positive_factors.append("The driver shows some baseline indicators that could still support recovery if addressed early.")

        risk_factors = []
        if tenure < 12:
            risk_factors.append("Short tenure suggests the driver is still building relationship depth and may be more vulnerable to turnover.")
        if income_stability < TRAINING_INCOME_STABILITY_MEDIAN:
            risk_factors.append("Income stability is below the training dataset median.")
        if total_business_sum < TRAINING_BUSINESS_SUM_MEDIAN:
            risk_factors.append("Total business value is below the training dataset median.")
        if rating_mean < 2.5:
            risk_factors.append("Below-average ratings may indicate service quality concerns that should be reviewed.")
        if rating_improved_val == 0:
            risk_factors.append("No recent rating improvement trend is visible, which can weaken confidence in long-term retention.")
        if not risk_factors:
            risk_factors.append("No acute warning signs are visible, but the driver should still be monitored closely to preserve retention momentum.")

        business_recommendation = [
            "Prioritize a targeted retention outreach plan focused on driver support and earnings coaching.",
            "Review recent service feedback and address the main factors contributing to weaker performance signals."
        ]
        retention_strategy = [
            "Offer tailored incentives and check-ins to improve engagement and strengthen driver confidence.",
            "Monitor progress closely over the next quarter and intervene early if performance or satisfaction trends decline."
        ]
        final_conclusion = (
            "Overall, this driver appears to need proactive business intervention to reduce the risk of attrition. "
            "A focused support strategy around engagement, earnings stability, and performance improvement would be the most effective next step."
        )
    else:
        overall = (
            f"The model classifies this profile as stay with an estimated retention probability of {1 - prob:.1%} "
            f"(churn probability {prob:.1%}). The notes below are rule-based profile context, not an explanation "
            "of the model's internal decision."
        )
        positive_factors = [
            "The driver has a healthy rating profile, which is a strong indicator of service quality and satisfaction.",
            "Business contribution appears meaningful, supporting a stable and engaged driver profile.",
            "The current profile suggests a solid foundation for long-term retention."
        ]
        risk_factors = [
            "No major churn warning signals were detected in the available profile.",
            "The main opportunity is to maintain current engagement and avoid performance decline."
        ]
        business_recommendation = [
            "Continue regular engagement and maintain the current support structure.",
            "Keep monitoring performance trends to preserve momentum and prevent future risk."
        ]
        retention_strategy = [
            "Maintain periodic check-ins and recognition to reinforce satisfaction and loyalty.",
            "Provide consistent support so the driver continues to perform at a stable level."
        ]
        final_conclusion = (
            "Overall, the driver appears to be in a healthy retention position based on the current model inputs. "
            "Continuing strong support and monitoring will help preserve this positive outlook."
        )

    return {
        "overall": overall,
        "positive_factors": positive_factors,
        "risk_factors": risk_factors,
        "business_recommendation": business_recommendation,
        "retention_strategy": retention_strategy,
        "final_conclusion": final_conclusion,
    }

col1, col2, col3 = st.columns(3)
with col1:
    st.markdown("<div class='metric-card'><div class='title'>Driver Age</div><div class='value'>" + str(age) + "</div></div>", unsafe_allow_html=True)
with col2:
    st.markdown("<div class='metric-card'><div class='title'>Driver Tenure</div><div class='value'>" + str(tenure) + " months</div></div>", unsafe_allow_html=True)
with col3:
    st.markdown("<div class='metric-card'><div class='title'>Average Rating</div><div class='value'>" + f"{rating_mean:.1f}/4</div></div>", unsafe_allow_html=True)

st.markdown("---")

if predict_clicked:
    pred = int(model.predict(input_df)[0])
    class_probabilities = np.asarray(model.predict_proba(input_df)[0], dtype=float)
    churn_class_index = list(model.classes_).index(1)
    if (
        len(class_probabilities) != len(model.classes_)
        or not np.isfinite(class_probabilities).all()
        or np.any(class_probabilities < 0)
        or np.any(class_probabilities > 1)
        or not np.isclose(np.sum(class_probabilities), 1.0)
    ):
        st.error("Prediction error: the model returned invalid class probabilities.")
        st.stop()
    prob = float(class_probabilities[churn_class_index])
    risk_level, risk_class = get_risk_level(prob)
    confidence_score = round(float(np.max(class_probabilities)) * 100, 1)

    prediction_text = "Churn" if pred == 1 else "Stay"
    prediction_color = f"risk-{risk_class}"
    prediction_icon = "⚠" if pred == 1 else "✅"

    st.markdown(
        f"""
        <div class='prediction-card {prediction_color}'>
            <div class='prediction-grid'>
                <div class='prediction-item'><span class='prediction-label'>Prediction</span><span class='prediction-value'>{prediction_icon} {prediction_text}</span></div>
                <div class='prediction-item'><span class='prediction-label'>Churn Probability</span><span class='prediction-value'>{prob:.1%}</span></div>
                <div class='prediction-item'><span class='prediction-label'>Risk Level</span><span class='prediction-value'>{risk_level}</span></div>
                <div class='prediction-item'><span class='prediction-label'>Confidence Score</span><span class='prediction-value'>{confidence_score:.1f}%</span></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(
        "Confidence is the model probability assigned to its predicted class; it is not model accuracy."
    )

    left_col, right_col = st.columns([1.1, 1])
    with left_col:
        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=prob * 100,
                title={"text": "Churn Probability", "font": {"color": "#E2E8F0", "size": 18}},
                gauge={
                    "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#64748B", "tickfont": {"color": "#94A3B8"}},
                    "bar": {"color": "#84CC16"},
                    "bgcolor": "rgba(0,0,0,0)",
                    "borderwidth": 0,
                    "steps": [
                        {"range": [0, 35], "color": "rgba(16, 185, 129, 0.22)"},
                        {"range": [35, 65], "color": "rgba(245, 158, 11, 0.2)"},
                        {"range": [65, 100], "color": "rgba(239, 68, 68, 0.2)"},
                    ],
                },
                number={"font": {"color": "#F8FAFC"}},
            )
        )
        gauge.update_layout(
            height=320,
            margin=dict(l=20, r=20, t=50, b=20),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#CBD5E1"),
        )
        st.plotly_chart(gauge, width="stretch")

    with right_col:
        feature_importance = get_feature_importance(model, input_df.columns)
        if feature_importance is not None:
            importance_df = pd.DataFrame({"Feature": input_df.columns, "Importance": feature_importance})
            importance_df = importance_df.sort_values("Importance", ascending=False).head(10)
            fig = px.bar(
                importance_df,
                x="Importance",
                y="Feature",
                orientation="h",
                color="Importance",
                color_continuous_scale="Blues",
                template="plotly_dark",
            )
            fig.update_traces(marker_cornerradius=6)
            fig.update_layout(
                title="Top Feature Importance",
                xaxis_title="Importance Score",
                yaxis_title="Feature",
                height=320,
                margin=dict(l=20, r=20, t=50, b=20),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#CBD5E1"),
                bargap=0.28,
                xaxis=dict(
                    title_font=dict(color="#94A3B8"),
                    tickfont=dict(color="#94A3B8"),
                    gridcolor="rgba(148, 163, 184, 0.16)",
                    zerolinecolor="rgba(148, 163, 184, 0.2)",
                ),
                yaxis=dict(
                    title_font=dict(color="#94A3B8"),
                    tickfont=dict(color="#CBD5E1"),
                    gridcolor="rgba(148, 163, 184, 0.1)",
                ),
            )
            st.plotly_chart(fig, width="stretch")
        else:
            st.markdown(
                "<div class='section-card'>⚠ Feature importance is not available for the current model configuration.</div>",
                unsafe_allow_html=True,
            )

    st.markdown("---")

    with st.expander("Advanced AI Explanation", expanded=True):
        explanation = build_business_explanation(
            pred,
            prob,
            tenure,
            income_stability,
            rating_mean,
            rating_improved_val,
            total_business_sum,
        )

        insight_col1, insight_col2 = st.columns(2)
        with insight_col1:
            st.markdown(
                """
                <div class='insight-card insight-blue'>
                    <div class='insight-title'>🧠 Overall Assessment</div>
                    <div class='insight-body'><p>""" + explanation["overall"] + """</p></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown(
                """
                <div class='insight-card insight-orange'>
                    <div class='insight-title'>⚠ Risk Factors</div>
                    <div class='insight-body'><ul><li>""" + "</li><li>".join(explanation["risk_factors"]) + """</li></ul></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with insight_col2:
            st.markdown(
                """
                <div class='insight-card insight-green'>
                    <div class='insight-title'>✅ Positive Factors</div>
                    <div class='insight-body'><ul><li>""" + "</li><li>".join(explanation["positive_factors"]) + """</li></ul></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown(
                """
                <div class='insight-card insight-blue'>
                    <div class='insight-title'>💡 Business Recommendations &amp; Retention Strategy</div>
                    <div class='insight-body'>
                        <ul>
                            <li>""" + "</li><li>".join(explanation["business_recommendation"] + explanation["retention_strategy"]) + """</li>
                        </ul>
                        <p style='margin-top:12px; color:#E2E8F0;'><b>Conclusion:</b> """ + explanation["final_conclusion"] + """</p>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown(
            """
            <div class='section-card'>
                <b>AI note</b><br>This explanation supports business decision-making and should be reviewed alongside human judgment.
            </div>
            """,
            unsafe_allow_html=True,
        )
else:
    st.markdown(
        """
        <div class='section-card'>
            <b>Ready for prediction</b><br>
            Configure the driver profile and select <b>Predict Churn</b> to generate a retention risk assessment.
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("---")
st.markdown(
    """
    <div style='text-align:center; color:#475569; padding-top:8px;'>
        <b>Built by Rushi</b><br>
        Machine Learning | Streamlit | Scikit-Learn | Plotly
    </div>
    """,
    unsafe_allow_html=True,
)