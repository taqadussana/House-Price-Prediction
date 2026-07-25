import json
import io
from datetime import datetime

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Page config + dark theme styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="House Price Predictor — Pakistan",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Pakistan localization settings
# ---------------------------------------------------------------------------
# Approx. exchange rate USD -> PKR. Adjust this to the current rate whenever
# you demo the app, since it drifts over time.
USD_TO_PKR = 280

# Plot size affects the final price as a simple multiplier on top of the
# model's base valuation (the underlying ML model doesn't have a plot-size
# feature, so this keeps the demo realistic without retraining).
PLOT_SIZES = {
    "5 Marla": 0.55,
    "7 Marla": 0.75,
    "10 Marla": 1.0,
    "1 Kanal": 1.85,
    "2 Kanal": 3.3,
}

def format_pkr(amount_pkr: float) -> str:
    """Format a PKR amount using Lac/Crore, the way Pakistani listings do."""
    if amount_pkr >= 1_00_00_000:  # 1 crore = 10,000,000
        return f"Rs {amount_pkr/1_00_00_000:,.2f} Crore"
    elif amount_pkr >= 1_00_000:  # 1 lac = 100,000
        return f"Rs {amount_pkr/1_00_000:,.2f} Lac"
    else:
        return f"Rs {amount_pkr:,.0f}"

st.markdown("""
<style>
    .stApp {
        background-color: #0b1410;
        color: #e9e4d4;
    }
    section[data-testid="stSidebar"] {
        background-color: #0f1c16;
        border-right: 1px solid #c9a24b33;
    }
    div[data-testid="stMetric"] {
        background-color: #12211a;
        border: 1px solid #c9a24b55;
        border-radius: 10px;
        padding: 15px;
    }
    div[data-testid="stMetricValue"] {
        color: #d9b95c !important;
    }
    .card {
        background-color: #12211a;
        border: 1px solid #c9a24b55;
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 15px;
    }
    h1, h2, h3 { color: #e9e4d4 !important; }
    h1 span, .stMarkdown h1 { color: #d9b95c; }
    hr { border-color: #c9a24b33 !important; }
    .stButton>button {
        background-color: #1d3a2a;
        color: #d9b95c;
        border: 1px solid #c9a24b;
        border-radius: 8px;
        padding: 0.6em 1.2em;
        font-weight: 600;
    }
    .stButton>button:hover {
        background-color: #c9a24b;
        color: #0b1410;
        border: 1px solid #c9a24b;
    }
    section[data-testid="stSidebar"] label, section[data-testid="stSidebar"] p {
        color: #e9e4d4 !important;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Load model + metrics
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load("model.pkl")

@st.cache_data
def load_metrics():
    with open("metrics.json") as f:
        return json.load(f)

model = load_model()
metrics = load_metrics()

FEATURE_LABELS = {
    "crim": "Crime Rate (Area)",
    "zn": "Open / Green Zoning (%)",
    "indus": "Nearby Industrial Area (%)",
    "chas": "Near Canal / River",
    "nox": "Pollution / Environment Index",
    "rm": "Average Rooms per Home",
    "age": "Building Age (% older construction)",
    "dis": "Distance to Business District",
    "rad": "Main Road / Highway Access",
    "tax": "Property Tax Rate",
    "ptratio": "School Quality Index (area)",
    "b": "Community Development Index",
    "lstat": "Lower-Income Population (%)",
}

# ---------------------------------------------------------------------------
# Preset "neighborhood" profiles (creative location selector)
# Values chosen to sit at realistic points within the dataset's ranges.
# ---------------------------------------------------------------------------
NEIGHBORHOODS = {
    # Premium gated / DHA-style societies (Lahore, Karachi, Islamabad)
    "DHA Lahore / DHA Karachi":     {"crim": 0.1, "zn": 35.0, "indus": 2.0,  "chas": 0, "nox": 0.4,  "rm": 7.6, "age": 20.0, "dis": 6.5, "rad": 3,  "tax": 260, "ptratio": 15.0, "b": 396.0, "lstat": 3.5},
    "Bahria Town (Lahore/Karachi)": {"crim": 0.2, "zn": 30.0, "indus": 2.5,  "chas": 0, "nox": 0.42, "rm": 7.2, "age": 18.0, "dis": 7.0, "rad": 4,  "tax": 270, "ptratio": 15.5, "b": 394.0, "lstat": 4.5},
    "F-7 / F-8 Islamabad":          {"crim": 0.15,"zn": 40.0, "indus": 1.5,  "chas": 0, "nox": 0.38, "rm": 7.8, "age": 30.0, "dis": 6.0, "rad": 3,  "tax": 255, "ptratio": 14.5, "b": 397.0, "lstat": 3.0},
    "Clifton / DHA Karachi (Sea view)": {"crim": 0.4,"zn": 15.0, "indus": 2.0, "chas": 1, "nox": 0.4, "rm": 7.0, "age": 35.0, "dis": 5.0, "rad": 4, "tax": 280, "ptratio": 16.0, "b": 393.0, "lstat": 5.0},
    # Middle-income established areas
    "Gulberg / Model Town Lahore":  {"crim": 0.6, "zn": 20.0, "indus": 5.0,  "chas": 0, "nox": 0.48, "rm": 6.4, "age": 55.0, "dis": 4.5, "rad": 6,  "tax": 320, "ptratio": 17.5, "b": 388.0, "lstat": 8.0},
    "Gulshan-e-Iqbal Karachi":      {"crim": 1.2, "zn": 12.0, "indus": 6.0,  "chas": 0, "nox": 0.5,  "rm": 6.0, "age": 60.0, "dis": 4.0, "rad": 7,  "tax": 340, "ptratio": 18.0, "b": 380.0, "lstat": 10.0},
    # Older / dense urban areas
    "Old City (Androon Lahore / Saddar Karachi)": {"crim": 6.0, "zn": 0.0, "indus": 15.0, "chas": 0, "nox": 0.65, "rm": 5.6, "age": 88.0, "dis": 2.2, "rad": 20, "tax": 600, "ptratio": 20.0, "b": 350.0, "lstat": 17.0},
    "Custom (set values manually)": None,
}

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("🏠 House Price Prediction Dashboard — Pakistan Edition")
st.caption("AI-powered valuation tool — Random Forest Regression model • Prices shown in PKR")

# ---------------------------------------------------------------------------
# Sidebar inputs
# ---------------------------------------------------------------------------
st.sidebar.header("📍 Property Details")

selected_neighborhood = st.sidebar.selectbox("Select Area / Society", list(NEIGHBORHOODS.keys()))
preset = NEIGHBORHOODS[selected_neighborhood]

def val(key, default):
    return preset[key] if preset else default

plot_size = st.sidebar.select_slider("Plot Size", options=list(PLOT_SIZES.keys()), value="10 Marla")

st.sidebar.subheader("Location & Environment")
crim = st.sidebar.number_input("Crime Rate (Area)", 0.0, 100.0, float(val("crim", 0.3)))
zn = st.sidebar.number_input("Open / Green Zoning (%)", 0.0, 100.0, float(val("zn", 0.0)))
indus = st.sidebar.number_input("Nearby Industrial Area (%)", 0.0, 30.0, float(val("indus", 7.0)))
chas = st.sidebar.selectbox("Near Canal / River", [0, 1], index=int(val("chas", 0)))
nox = st.sidebar.slider("Pollution / Environment Index", 0.3, 0.9, float(val("nox", 0.5)))

st.sidebar.subheader("Structure")
rm = st.sidebar.slider("Average Rooms per Home", 3.0, 9.0, float(val("rm", 6.0)))
age = st.sidebar.slider("Building Age (% older construction)", 0.0, 100.0, float(val("age", 50.0)))

st.sidebar.subheader("Accessibility & Taxes")
dis = st.sidebar.number_input("Distance to Business District", 1.0, 12.0, float(val("dis", 4.0)))
rad = st.sidebar.number_input("Main Road / Highway Access", 1, 24, int(val("rad", 5)))
tax = st.sidebar.number_input("Property Tax Rate", 100, 800, int(val("tax", 300)))
ptratio = st.sidebar.slider("School Quality Index (area)", 12.0, 22.0, float(val("ptratio", 18.0)))

st.sidebar.subheader("Demographics")
b = st.sidebar.number_input("Community Development Index", 0.0, 400.0, float(val("b", 390.0)))
lstat = st.sidebar.slider("Lower-Income Population (%)", 1.0, 40.0, float(val("lstat", 10.0)))

predict_btn = st.sidebar.button("🔮 Predict Price", use_container_width=True)

# ---------------------------------------------------------------------------
# Model accuracy row (always visible)
# ---------------------------------------------------------------------------
st.subheader("📊 Model Performance")
c1, c2, c3, c4 = st.columns(4)
mae_pkr = metrics['mae'] * 1000 * USD_TO_PKR
rmse_pkr = metrics['rmse'] * 1000 * USD_TO_PKR
c1.metric("R² Score", f"{metrics['r2_score']*100:.1f}%")
c2.metric("Mean Abs. Error", format_pkr(mae_pkr))
c3.metric("RMSE", format_pkr(rmse_pkr))
c4.metric("Training Samples", metrics["n_train"])

st.divider()

# ---------------------------------------------------------------------------
# Prediction + visuals
# ---------------------------------------------------------------------------
input_df = pd.DataFrame([[crim, zn, indus, chas, nox, rm, age, dis, rad, tax, ptratio, b, lstat]],
                         columns=metrics["feature_columns"])

if predict_btn:
    prediction_usd = model.predict(input_df)[0] * 1000
    price_pkr = prediction_usd * USD_TO_PKR * PLOT_SIZES[plot_size]

    left, right = st.columns([1, 1.3])

    with left:
        st.markdown("### 💵 Estimated Price")
        st.markdown(f"""
        <div class="card">
            <h1 style="color:#d9b95c; font-size:40px; margin:0;">{format_pkr(price_pkr)}</h1>
            <p style="color:#9fb0a3;">Area: {selected_neighborhood} • Plot size: {plot_size}</p>
        </div>
        """, unsafe_allow_html=True)

        # Downloadable report
        report = io.StringIO()
        report.write("HOUSE PRICE PREDICTION REPORT (PAKISTAN)\n")
        report.write("=" * 40 + "\n")
        report.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
        report.write(f"Area / Society: {selected_neighborhood}\n")
        report.write(f"Plot Size: {plot_size}\n")
        report.write(f"Estimated Price: {format_pkr(price_pkr)}\n\n")
        report.write("Input Features:\n")
        for col in metrics["feature_columns"]:
            report.write(f"  {FEATURE_LABELS.get(col, col)}: {input_df[col].values[0]}\n")
        report.write("\nModel Info:\n")
        report.write(f"  R2 Score: {metrics['r2_score']}\n")
        report.write(f"  MAE: {format_pkr(mae_pkr)}\n")
        report.write(f"  RMSE: {format_pkr(rmse_pkr)}\n")
        report.write(f"\nNote: Exchange rate used ~1 USD = {USD_TO_PKR} PKR (approximate, update as needed).\n")

        st.download_button(
            "📥 Download Prediction Report",
            data=report.getvalue(),
            file_name=f"price_report_{datetime.now().strftime('%Y%m%d_%H%M')}.txt",
            mime="text/plain",
            use_container_width=True,
        )

    with right:
        # Price gauge (shown in Lac PKR for readability)
        price_lac = price_pkr / 1_00_000
        gauge_max = 400  # Lac (~4 Crore ceiling for the gauge scale)
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=price_lac,
            number={"suffix": " Lac", "valueformat": ",.1f", "font": {"color": "#d9b95c"}},
            title={"text": "Price Gauge (PKR Lac)", "font": {"color": "#e9e4d4"}},
            gauge={
                "axis": {"range": [0, gauge_max], "tickcolor": "#e9e4d4"},
                "bar": {"color": "#d9b95c"},
                "bgcolor": "#12211a",
                "bordercolor": "rgba(201,162,75,0.33)",
                "steps": [
                    {"range": [0, gauge_max*0.33], "color": "#16281f"},
                    {"range": [gauge_max*0.33, gauge_max*0.66], "color": "#1d3a2a"},
                    {"range": [gauge_max*0.66, gauge_max], "color": "#274a35"},
                ],
            },
        ))
        fig_gauge.update_layout(
            paper_bgcolor="#0b1410", font={"color": "#e9e4d4"}, height=320,
            margin=dict(l=20, r=20, t=50, b=20),
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

    st.divider()

# ---------------------------------------------------------------------------
# Feature importance chart (always visible)
# ---------------------------------------------------------------------------
st.subheader("📈 What Drives the Price?")
importances = metrics["feature_importances"]
labels = [FEATURE_LABELS.get(k, k) for k in importances.keys()]
values = list(importances.values())

fig_imp = go.Figure(go.Bar(
    x=values,
    y=labels,
    orientation="h",
    marker=dict(color=values, colorscale=[[0, "#1d3a2a"], [0.5, "#3e6b4a"], [1, "#d9b95c"]]),
))
fig_imp.update_layout(
    paper_bgcolor="#0b1410", plot_bgcolor="#0b1410",
    font={"color": "#e9e4d4"},
    xaxis_title="Relative Importance",
    xaxis=dict(gridcolor="rgba(201,162,75,0.13)"),
    yaxis=dict(gridcolor="rgba(201,162,75,0.13)", categoryorder="total ascending"),
    height=450,
    margin=dict(l=10, r=10, t=10, b=10),
)
st.plotly_chart(fig_imp, use_container_width=True)

st.caption("Built with Streamlit, Scikit-learn & Plotly — Random Forest Regressor, localized for the Pakistani property market.")
