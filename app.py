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
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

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
    "crim": "Crime Rate",
    "zn": "Residential Land Zoned (%)",
    "indus": "Industrial Area (%)",
    "chas": "Near River (0/1)",
    "nox": "Nitric Oxide Level",
    "rm": "Average Rooms per Home",
    "age": "House Age (%built pre-1940)",
    "dis": "Distance to Employment Centers",
    "rad": "Highway Accessibility Index",
    "tax": "Property Tax Rate",
    "ptratio": "Pupil-Teacher Ratio",
    "b": "Demographic Index (B)",
    "lstat": "Lower Status Population (%)",
}

# ---------------------------------------------------------------------------
# Preset "neighborhood" profiles (creative location selector)
# Values chosen to sit at realistic points within the dataset's ranges.
# ---------------------------------------------------------------------------
NEIGHBORHOODS = {
    "Downtown / Urban Core":      {"crim": 8.5, "zn": 0.0,  "indus": 18.1, "chas": 0, "nox": 0.67, "rm": 5.9, "age": 90.0, "dis": 2.0, "rad": 24, "tax": 666, "ptratio": 20.2, "b": 350.0, "lstat": 18.0},
    "Suburban Family Area":       {"crim": 0.3, "zn": 25.0, "indus": 5.0,  "chas": 0, "nox": 0.45, "rm": 6.5, "age": 45.0, "dis": 5.5, "rad": 5,  "tax": 300, "ptratio": 17.0, "b": 390.0, "lstat": 8.0},
    "Riverside / Waterfront":     {"crim": 0.5, "zn": 10.0, "indus": 4.0,  "chas": 1, "nox": 0.4,  "rm": 7.0, "age": 40.0, "dis": 6.0, "rad": 4,  "tax": 280, "ptratio": 16.0, "b": 393.0, "lstat": 6.0},
    "Industrial District":        {"crim": 5.0, "zn": 0.0,  "indus": 20.0, "chas": 0, "nox": 0.7,  "rm": 5.7, "age": 85.0, "dis": 2.5, "rad": 20, "tax": 600, "ptratio": 19.0, "b": 360.0, "lstat": 16.0},
    "Premium Gated Community":    {"crim": 0.05,"zn": 40.0, "indus": 2.0,  "chas": 0, "nox": 0.4,  "rm": 7.8, "age": 25.0, "dis": 7.5, "rad": 3,  "tax": 250, "ptratio": 15.0, "b": 396.0, "lstat": 3.0},
    "Custom (set values manually)": None,
}

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("🏠 House Price Prediction Dashboard")
st.caption("AI-powered valuation tool — Random Forest Regression model")

# ---------------------------------------------------------------------------
# Sidebar inputs
# ---------------------------------------------------------------------------
st.sidebar.header("📍 Property Details")

selected_neighborhood = st.sidebar.selectbox("Select Neighborhood / Area Profile", list(NEIGHBORHOODS.keys()))
preset = NEIGHBORHOODS[selected_neighborhood]

def val(key, default):
    return preset[key] if preset else default

st.sidebar.subheader("Location & Environment")
crim = st.sidebar.number_input("Crime Rate", 0.0, 100.0, float(val("crim", 0.3)))
zn = st.sidebar.number_input("Residential Land Zoned (%)", 0.0, 100.0, float(val("zn", 0.0)))
indus = st.sidebar.number_input("Industrial Area (%)", 0.0, 30.0, float(val("indus", 7.0)))
chas = st.sidebar.selectbox("Near River", [0, 1], index=int(val("chas", 0)))
nox = st.sidebar.slider("Nitric Oxide Level", 0.3, 0.9, float(val("nox", 0.5)))

st.sidebar.subheader("Structure")
rm = st.sidebar.slider("Average Rooms per Home", 3.0, 9.0, float(val("rm", 6.0)))
age = st.sidebar.slider("House Age (% built pre-1940)", 0.0, 100.0, float(val("age", 50.0)))

st.sidebar.subheader("Accessibility & Taxes")
dis = st.sidebar.number_input("Distance to Employment Centers", 1.0, 12.0, float(val("dis", 4.0)))
rad = st.sidebar.number_input("Highway Accessibility Index", 1, 24, int(val("rad", 5)))
tax = st.sidebar.number_input("Property Tax Rate", 100, 800, int(val("tax", 300)))
ptratio = st.sidebar.slider("Pupil-Teacher Ratio", 12.0, 22.0, float(val("ptratio", 18.0)))

st.sidebar.subheader("Demographics")
b = st.sidebar.number_input("Demographic Index (B)", 0.0, 400.0, float(val("b", 390.0)))
lstat = st.sidebar.slider("Lower Status Population (%)", 1.0, 40.0, float(val("lstat", 10.0)))

predict_btn = st.sidebar.button("🔮 Predict Price", use_container_width=True)

# ---------------------------------------------------------------------------
# Model accuracy row (always visible)
# ---------------------------------------------------------------------------
st.subheader("📊 Model Performance")
c1, c2, c3, c4 = st.columns(4)
c1.metric("R² Score", f"{metrics['r2_score']*100:.1f}%")
c2.metric("Mean Abs. Error", f"${metrics['mae']*1000:,.0f}")
c3.metric("RMSE", f"${metrics['rmse']*1000:,.0f}")
c4.metric("Training Samples", metrics["n_train"])

st.divider()

# ---------------------------------------------------------------------------
# Prediction + visuals
# ---------------------------------------------------------------------------
input_df = pd.DataFrame([[crim, zn, indus, chas, nox, rm, age, dis, rad, tax, ptratio, b, lstat]],
                         columns=metrics["feature_columns"])

if predict_btn:
    prediction = model.predict(input_df)[0]
    price = prediction * 1000

    left, right = st.columns([1, 1.3])

    with left:
        st.markdown("### 💵 Estimated Price")
        st.markdown(f"""
        <div class="card">
            <h1 style="color:#d9b95c; font-size:48px; margin:0;">${price:,.0f}</h1>
            <p style="color:#9fb0a3;">Neighborhood: {selected_neighborhood}</p>
        </div>
        """, unsafe_allow_html=True)

        # Downloadable report
        report = io.StringIO()
        report.write("HOUSE PRICE PREDICTION REPORT\n")
        report.write("=" * 40 + "\n")
        report.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
        report.write(f"Neighborhood profile: {selected_neighborhood}\n")
        report.write(f"Estimated Price: ${price:,.0f}\n\n")
        report.write("Input Features:\n")
        for col in metrics["feature_columns"]:
            report.write(f"  {FEATURE_LABELS.get(col, col)}: {input_df[col].values[0]}\n")
        report.write("\nModel Info:\n")
        report.write(f"  R2 Score: {metrics['r2_score']}\n")
        report.write(f"  MAE: ${metrics['mae']*1000:,.0f}\n")
        report.write(f"  RMSE: ${metrics['rmse']*1000:,.0f}\n")

        st.download_button(
            "📥 Download Prediction Report",
            data=report.getvalue(),
            file_name=f"price_report_{datetime.now().strftime('%Y%m%d_%H%M')}.txt",
            mime="text/plain",
            use_container_width=True,
        )

    with right:
        # Price gauge
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=price,
            number={"prefix": "$", "valueformat": ",.0f", "font": {"color": "#d9b95c"}},
            title={"text": "Price Gauge", "font": {"color": "#e9e4d4"}},
            gauge={
                "axis": {"range": [0, 55000], "tickcolor": "#e9e4d4"},
                "bar": {"color": "#d9b95c"},
                "bgcolor": "#12211a",
                "bordercolor": "rgba(201,162,75,0.33)",
                "steps": [
                    {"range": [0, 18000], "color": "#16281f"},
                    {"range": [18000, 35000], "color": "#1d3a2a"},
                    {"range": [35000, 55000], "color": "#274a35"},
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

st.caption("Built with Streamlit, Scikit-learn & Plotly — Random Forest Regressor trained on housing market data.")
