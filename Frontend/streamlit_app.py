# Frontend/streamlit_app.py

import streamlit as st
import numpy as np
import pandas as pd
import joblib
import os

st.set_page_config(page_title="Crop Yield Prediction", page_icon="🌾", layout="wide")

BASE_DIR      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTIFACTS_DIR = os.path.join(BASE_DIR, "Data", "artifacts")
MODELS_DIR    = os.path.join(ARTIFACTS_DIR, "models")


@st.cache_resource
def load_shared_artifacts():
    scaler   = joblib.load(os.path.join(ARTIFACTS_DIR, "scaler.pkl"))
    features = joblib.load(os.path.join(ARTIFACTS_DIR, "feature_columns.pkl"))
    return scaler, features


@st.cache_resource
def load_model(key):
    path = (os.path.join(BASE_DIR, "model.pkl") if key == "best"
            else os.path.join(MODELS_DIR, key + ".pkl"))
    return joblib.load(path)


def get_available_models():
    manifest = os.path.join(MODELS_DIR, "model_manifest.csv")
    if os.path.exists(manifest):
        df = pd.read_csv(manifest)
        return {r["model_name"]: r["model_name"].replace(" ", "_").lower()
                for _, r in df.iterrows()}
    return {"Best Model": "best"}


try:
    scaler, feature_columns = load_shared_artifacts()
except Exception as e:
    st.error(f"❌ Could not load artifacts: {e}")
    st.stop()

available_models = get_available_models()

# ── Styling ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.stApp {
    background-image: url("https://images.unsplash.com/photo-1500382017468-9049fed747ef");
    background-size: cover; background-attachment: fixed;
}
.stButton>button {
    background-color: #2e7d32; color: white; border-radius: 10px;
    height: 3em; width: 100%; font-size: 18px; font-weight: 600;
}
.stButton>button:hover { background-color: #1b5e20; }
.result-box {
    padding: 28px; border-radius: 16px; text-align: center;
    margin-top: 24px; box-shadow: 0 4px 14px rgba(0,0,0,0.12);
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<h1 style='text-align:center; font-size:52px; color:#1b5e20;'>🌾 Crop Yield Prediction</h1>
<p style='text-align:center; font-size:18px; color:#333;'>
    Smart Agriculture · N·P·K · Soil · Weather · AI-powered forecasting 🌱
</p>
""", unsafe_allow_html=True)


def get_yield_tier(value):
    if value < 2.0:
        return ("🔴 Low Yield",    "#fdecea", "#c62828",
                "Yield is below average. Check soil nutrients (N, P, K), "
                "pH balance, and irrigation levels.")
    elif value < 4.5:
        return ("🟡 Moderate Yield", "#fff8e1", "#f57f17",
                "Yield is average. Consider optimising NPK fertiliser ratio "
                "and adjusting irrigation schedule.")
    else:
        return ("🟢 High Yield",   "#e8f5e9", "#2e7d32",
                "Excellent yield expected! Soil nutrients and climate "
                "conditions are well-balanced. Maintain current practices.")


def build_input(inputs: dict) -> np.ndarray:
    """
    Builds the scaled input vector matching the training feature columns exactly.
    Handles: numeric nutrients, climate features, engineered features, OHE dummies.
    """
    vec = {}

    # Direct numeric features
    direct = ['N', 'P', 'K', 'pH',
              'Temperature (°C)', 'Humidity (%)', 'Rainfall (mm)']
    for col in direct:
        vec[col] = inputs.get(col, 0.0)

    # Engineered features
    N, P, K    = inputs.get('N', 0), inputs.get('P', 0), inputs.get('K', 0)
    temp       = inputs.get('Temperature (°C)', 0)
    hum        = inputs.get('Humidity (%)', 1)
    rain       = inputs.get('Rainfall (mm)', 0)
    ph         = inputs.get('pH', 6.5)

    vec['NPK_sum']         = N + P + K
    vec['NP_ratio']        = N / (P + 1e-5)
    vec['NK_ratio']        = N / (K + 1e-5)
    vec['pH_deviation']    = abs(ph - 6.5)
    vec['Temp_x_Humidity'] = temp * hum
    vec['Rain_per_Humidity'] = rain / (hum + 1e-5)

    # One-hot dummies
    for col in feature_columns:
        if col in vec:
            continue
        if 'Soil Type_' in col:
            vec[col] = 1 if col == f"Soil Type_{inputs.get('Soil Type','')}" else 0
        elif 'Weather Condition_' in col:
            vec[col] = 1 if col == f"Weather Condition_{inputs.get('Weather Condition','')}" else 0
        elif 'Crop Type_' in col:
            vec[col] = 1 if col == f"Crop Type_{inputs.get('Crop Type','')}" else 0
        else:
            vec[col] = 0

    arr    = np.array([vec.get(col, 0) for col in feature_columns]).reshape(1, -1)
    return scaler.transform(arr)


# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2 = st.tabs(["🌾 Predict Yield", "📊 Model Comparison"])

# ────────────────────────────────── TAB 1 ─────────────────────────────────────
with tab1:
    st.markdown("### 📋 Enter Farm & Environmental Details")

    selected_model_name = st.selectbox(
        "🤖 Choose Prediction Model", list(available_models.keys()),
        help="All models trained and compared in model_training.py")

    try:
        active_model = load_model(available_models[selected_model_name])
    except Exception as e:
        st.error(f"❌ Could not load '{selected_model_name}': {e}. Run model_training.py first.")
        st.stop()

    st.divider()

    col1, col2, col3 = st.columns(3, gap="large")

    with col1:
        st.subheader("🧪 Soil Nutrients")
        N   = st.number_input("Nitrogen — N (kg/ha)",    0.0, 200.0, 50.0, 1.0)
        P   = st.number_input("Phosphorus — P (kg/ha)",  0.0, 200.0, 50.0, 1.0)
        K   = st.number_input("Potassium — K (kg/ha)",   0.0, 200.0, 50.0, 1.0)
        ph  = st.number_input("Soil pH",                 0.0,  14.0,  6.5, 0.1,
                              help="Optimal range is 6.0–7.0 for most crops")

    with col2:
        st.subheader("🌡️ Climate Conditions")
        temp = st.number_input("Temperature (°C)", -10.0, 60.0, 25.0, 0.5)
        rain = st.number_input("Rainfall (mm)",      0.0, 5000.0, 100.0, 5.0)
        hum  = st.number_input("Humidity (%)",       0.0,  100.0,  60.0, 1.0)

    with col3:
        st.subheader("🌱 Crop & Soil Info")
        soil_opts    = sorted({c.replace("Soil Type_","")          for c in feature_columns if "Soil Type_"         in c}) or ["Loamy","Peaty","Sandy","Silty","Clay"]
        weather_opts = sorted({c.replace("Weather Condition_","")  for c in feature_columns if "Weather Condition_" in c}) or ["Sunny","Rainy","Stormy","Cloudy"]
        crop_opts    = sorted({c.replace("Crop Type_","")          for c in feature_columns if "Crop Type_"         in c}) or ["Wheat","Rice","Corn","Soybeans","Barley"]

        soil_type = st.selectbox("Soil Type",         soil_opts)
        weather   = st.selectbox("Weather Condition", weather_opts)
        crop      = st.selectbox("Crop Type",         crop_opts)

    st.divider()

    if st.button("🚀 Predict Yield"):
        user_inputs = {
            'N': N, 'P': P, 'K': K, 'pH': ph,
            'Temperature (°C)': temp,
            'Rainfall (mm)'   : rain,
            'Humidity (%)'    : hum,
            'Soil Type'       : soil_type,
            'Weather Condition': weather,
            'Crop Type'       : crop,
        }

        try:
            input_scaled = build_input(user_inputs)
            prediction   = float(active_model.predict(input_scaled)[0])
        except Exception as e:
            st.error(f"Prediction error: {e}")
            st.stop()

        tier_label, bg_color, text_color, advice = get_yield_tier(prediction)

        st.markdown(f"""
        <div class="result-box" style="background-color:{bg_color};">
            <p style="color:#555; font-size:14px; margin-bottom:4px;">
                Predicted by: <strong>{selected_model_name}</strong>
            </p>
            <h2 style="color:{text_color}; margin:4px 0;">{tier_label}</h2>
            <h1 style="color:#1b5e20; font-size:52px; margin:8px 0;">
                {prediction:.2f}
                <span style="font-size:22px;">tons / hectare</span>
            </h1>
            <p style="color:#444; font-size:15px; max-width:600px; margin:10px auto 0;">
                {advice}
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("#### 📈 Yield Gauge")
        st.progress(min(prediction / 10.0, 1.0))
        st.caption(f"Predicted: **{prediction:.2f}** / ~10 tons per hectare (estimated max)")

        with st.expander("📋 Full Input Summary"):
            rows = {
                "Model"           : selected_model_name,
                "Crop Type"       : crop,
                "Soil Type"       : soil_type,
                "Weather"         : weather,
                "N (kg/ha)"       : N,
                "P (kg/ha)"       : P,
                "K (kg/ha)"       : K,
                "pH"              : ph,
                "Temperature (°C)": temp,
                "Rainfall (mm)"   : rain,
                "Humidity (%)"    : hum,
                "NPK Sum"         : N + P + K,
                "pH Deviation"    : round(abs(ph - 6.5), 3),
            }
            st.table(pd.DataFrame(rows.items(), columns=["Parameter", "Value"]))

# ────────────────────────────────── TAB 2 ─────────────────────────────────────
with tab2:
    st.markdown("### 📊 Model Comparison — Test Set Results")
    csv_path = os.path.join(ARTIFACTS_DIR, "model_comparison.csv")

    if os.path.exists(csv_path):
        comp_df = pd.read_csv(csv_path, index_col=0)

        def highlight_best(s):
            if s.name in ("R²", "Adj.R²", "EVS"):
                best = s.max()
                return ["background-color:#c8e6c9;font-weight:bold"
                        if v == best else "" for v in s]
            elif s.name in ("MAE", "MSE", "RMSE", "MAPE%"):
                best = s.min()
                return ["background-color:#c8e6c9;font-weight:bold"
                        if v == best else "" for v in s]
            elif s.name == "MBE":
                best = s.abs().min()
                return ["background-color:#c8e6c9;font-weight:bold"
                        if abs(v) == best else "" for v in s]
            return [""] * len(s)

        st.dataframe(comp_df.style.apply(highlight_best), use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### R² Score (higher = better)")
            if "R²" in comp_df.columns:
                st.bar_chart(comp_df[["R²"]].sort_values("R²", ascending=True))
        with c2:
            st.markdown("#### MAE (lower = better)")
            if "MAE" in comp_df.columns:
                st.bar_chart(comp_df[["MAE"]].sort_values("MAE", ascending=False))

        best = comp_df["R²"].idxmax() if "R²" in comp_df.columns else "—"
        st.success(f"🏆 Best model: **{best}**")

    else:
        st.info("ℹ️ Run `Scripts/model_training.py` to generate comparison data.")
        st.table(pd.DataFrame({
            "Model"       : ["Linear Regression","Decision Tree","KNN","Random Forest","Gradient Boosting"],
            "Type"        : ["Linear","Tree","Instance","Ensemble-Bagging","Ensemble-Boosting"],
            "Metrics Used": ["MAE, MSE, RMSE, MAPE, R², Adj.R², MBE, EVS"] * 5,
        }))

st.divider()
st.markdown("<p style='text-align:center;color:#888;font-size:13px;'>"
            "Crop Yield Prediction · N·P·K Soil Dataset · 5 Models · 8 Metrics · Capstone</p>",
            unsafe_allow_html=True)