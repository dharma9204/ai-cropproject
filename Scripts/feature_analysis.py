# Scripts/feature_analysis.py

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os

TARGET       = 'yeild'
NUTRIENT_COLS = ['N', 'P', 'K']


def load_data(filepath):
    try:
        df = pd.read_csv(filepath)
        print(f"[INFO] Loaded: {filepath}  |  Shape: {df.shape}")
        return df
    except FileNotFoundError:
        print(f"[ERROR] File not found: {filepath}")
        return None


TARGET        = 'yeild'
NUTRIENT_COLS = ['N', 'P', 'K']


def feature_engineering(df):
    target_col = TARGET
    print(f"[INFO] Target: '{target_col}'")
    print(f"[INFO] Columns found: {df.columns.tolist()}")

    X = df.drop(columns=[target_col]).copy()
    y = df[target_col].copy()

    # Soil nutrient interactions
    if all(c in X.columns for c in ['N', 'P', 'K']):
        X['NPK_sum']  = X['N'] + X['P'] + X['K']
        X['NP_ratio'] = X['N'] / (X['P'] + 1e-5)
        X['NK_ratio'] = X['N'] / (X['K'] + 1e-5)
        print("[INFO] Added features: NPK_sum, NP_ratio, NK_ratio")

    # Temperature × Fertilizer interaction
    if 'temp' in X.columns and 'Fertilizer' in X.columns:
        X['Temp_x_Fertilizer'] = X['temp'] * X['Fertilizer']
        print("[INFO] Added feature: Temp_x_Fertilizer")

    # No categorical columns in this dataset — skip get_dummies
    print(f"\n[INFO] Total features: {X.shape[1]}")
    print(f"[INFO] Features: {list(X.columns)}\n")
    return X, y


def split_and_scale(X, y, test_size=0.2, random_state=42):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    print(f"[INFO] Train: {X_train.shape[0]} rows  |  Test: {X_test.shape[0]} rows")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    stats = pd.DataFrame({
        'feature': list(X.columns),
        'mean'   : scaler.mean_.round(4),
        'std'    : scaler.scale_.round(4),
    })
    print("\n[INFO] Scaler stats (first 10 features):")
    print(stats.head(10).to_string(index=False))

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


def save_artifacts(X_train, X_test, y_train, y_test, scaler, feature_names, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    joblib.dump(scaler,        os.path.join(output_dir, 'scaler.pkl'))
    joblib.dump(feature_names, os.path.join(output_dir, 'feature_columns.pkl'))

    pd.DataFrame(X_train, columns=feature_names).to_csv(
        os.path.join(output_dir, 'X_train.csv'), index=False)
    pd.DataFrame(X_test, columns=feature_names).to_csv(
        os.path.join(output_dir, 'X_test.csv'), index=False)
    y_train.to_csv(os.path.join(output_dir, 'y_train.csv'), index=False)
    y_test.to_csv(os.path.join(output_dir, 'y_test.csv'),  index=False)

    print(f"[INFO] All artifacts saved to: {output_dir}")


if __name__ == "__main__":
    BASE_DIR      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_PATH     = os.path.join(BASE_DIR, 'Data', 'cleaned_data', 'cleaned_data.csv')
    ARTIFACTS_DIR = os.path.join(BASE_DIR, 'Data', 'artifacts')

    df = load_data(DATA_PATH)
    if df is not None:
        X, y = feature_engineering(df)
        X_train, X_test, y_train, y_test, scaler = split_and_scale(X, y)
        save_artifacts(X_train, X_test, y_train, y_test,
                       scaler, list(X.columns), ARTIFACTS_DIR)