# 🌾 Crop Yield Prediction — Capstone Project

## Project Overview
An end-to-end Machine Learning pipeline that predicts **crop yield (tons/hectare)**
based on environmental and agronomic inputs.  The project covers data cleaning,
exploratory data analysis, feature engineering, model training, hyperparameter
tuning, and an interactive Streamlit web application.

---

## Folder Structure
```
Capstone Project/
├── Data/
│   ├── raw_data/           # Raw crop_yield.csv
│   ├── cleaned_data/       # cleaned_data.csv (output of Data_cleaning.py)
│   └── artifacts/          # scaler.pkl · feature_columns.pkl · train/test CSVs
├── Frontend/
│   └── streamlit_app.py    # Interactive Streamlit UI
├── Scripts/
│   ├── Data_cleaning.py    # Missing values · outliers · duplicates
│   ├── eda_analysis.py     # Visualisations — distributions · heatmap · categoricals
│   ├── feature_analysis.py # Encoding · interaction features · train/test split · scaling
│   ├── model_training.py   # Random Forest training · cross-validation · evaluation
│   └── model_tuning.py     # GridSearchCV hyperparameter tuning · full evaluation
├── model.pkl               # Trained model (saved by model_training.py)
├── tuned_model.pkl         # Best tuned model (saved by model_tuning.py)
├── requirements.txt
└── readme.md
```

---

## Setup

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Data Pipeline (in order)
```bash
# Step 1 — Clean raw data
python Scripts/Data_cleaning.py

# Step 2 — Exploratory Data Analysis (plots saved to Data/eda_results/)
python Scripts/eda_analysis.py

# Step 3 — Feature engineering & train/test split (saves artifacts)
python Scripts/feature_analysis.py

# Step 4 — Train the base model
python Scripts/model_training.py

# Step 5 (optional) — Hyperparameter tuning
python Scripts/model_tuning.py
```

### 3. Launch the Streamlit App
```bash
streamlit run Frontend/streamlit_app.py
```
Open **http://localhost:8501** in your browser.

---

## What's New / Improvements

| Area | Change |
|---|---|
| **Data_cleaning.py** | Added `inspect_data()`, per-column missing-value logging, IQR outlier removal |
| **eda_analysis.py** | Fixed duplicate `histplot` call; added box-plots, categorical count charts, yield-by-category plots |
| **feature_analysis.py** | `drop_first=False` with full logging; added `Temp_x_Humidity` & `Rain_per_Humidity` interaction features; scaler stats report |
| **model_training.py** | Increased to 200 trees; added `min_samples_leaf`, `max_features`; added 5-fold CV; MAPE metric; feature importance bar chart |
| **model_tuning.py** | Wider param grid; cv=5; full test-set evaluation after tuning; top-5 combos printed |
| **streamlit_app.py** | **Yield tier interpretation** (Low / Moderate / High) with colour-coded cards and actionable advice; options auto-derived from `feature_columns.pkl`; input validation; progress gauge; `@st.cache_resource` for fast reload |

---

## Features
- **Data Cleaning** — missing value imputation, duplicate removal, IQR outlier filtering
- **EDA** — distribution plots, correlation heatmap, categorical analysis, yield breakdowns
- **Feature Engineering** — one-hot encoding, interaction features, StandardScaler
- **Modelling** — Random Forest Regressor with cross-validation and full metric suite
- **Tuning** — GridSearchCV across 5 hyperparameters
- **Frontend** — Streamlit app with yield tier classification (Low / Moderate / High)
# ai-cropproject
