# Scripts/Data_cleaning.py

import pandas as pd
import numpy as np
import os


def load_data(filepath):
    try:
        df = pd.read_csv(filepath)
        print(f"[INFO] Loaded: {filepath}  |  Shape: {df.shape}")
        return df
    except FileNotFoundError:
        print(f"[ERROR] File not found: {filepath}")
        return None


def inspect_data(df):
    print("\n========== DATA INSPECTION ==========")
    print(f"Shape      : {df.shape}")
    print(f"Duplicates : {df.duplicated().sum()}")
    print(f"\nMissing Values:\n{df.isnull().sum()}")
    print(f"\nData Types:\n{df.dtypes}")
    print(f"\nBasic Stats:\n{df.describe().round(2)}")
    print("=====================================\n")


def standardise_columns(df):
    """
    Normalises column names to a consistent format so the rest
    of the pipeline always sees the same names regardless of how
    Kaggle delivers the CSV (spaces, mixed case, etc.).
    """
    rename_map = {}
    for col in df.columns:
        stripped = col.strip()
        # Map common variants to canonical names
        lower = stripped.lower()
        if lower in ('n', 'nitrogen'):
            rename_map[col] = 'N'
        elif lower in ('p', 'phosphorus', 'phosphorous'):
            rename_map[col] = 'P'
        elif lower in ('k', 'potassium'):
            rename_map[col] = 'K'
        elif lower in ('ph', 'soil_ph', 'soil ph'):
            rename_map[col] = 'pH'
        elif 'temperature' in lower:
            rename_map[col] = 'Temperature (°C)'
        elif 'humidity' in lower:
            rename_map[col] = 'Humidity (%)'
        elif 'rainfall' in lower:
            rename_map[col] = 'Rainfall (mm)'
        elif 'soil' in lower and 'type' in lower:
            rename_map[col] = 'Soil Type'
        elif 'weather' in lower:
            rename_map[col] = 'Weather Condition'
        elif 'crop' in lower and 'type' in lower:
            rename_map[col] = 'Crop Type'
        elif lower in ('crop', 'crop_name', 'label'):
            rename_map[col] = 'Crop Type'
        elif 'yield' in lower:
            rename_map[col] = 'Yield (tons/hectare)'

    df = df.rename(columns=rename_map)
    print(f"[INFO] Columns after standardisation: {df.columns.tolist()}")
    return df


def handle_missing_values(df):
    numeric_cols = df.select_dtypes(include='number').columns
    cat_cols     = df.select_dtypes(include='object').columns

    for col in numeric_cols:
        missing = df[col].isnull().sum()
        if missing > 0:
            median_val = df[col].median()
            df[col].fillna(median_val, inplace=True)
            print(f"[INFO] '{col}': filled {missing} nulls with median ({median_val:.4f})")

    for col in cat_cols:
        missing = df[col].isnull().sum()
        if missing > 0:
            mode_val = df[col].mode()[0]
            df[col].fillna(mode_val, inplace=True)
            print(f"[INFO] '{col}': filled {missing} nulls with mode ('{mode_val}')")

    return df


def remove_duplicates(df):
    before = len(df)
    df = df.drop_duplicates()
    removed = before - len(df)
    print(f"[INFO] Duplicates removed: {removed}")
    return df


def remove_outliers_iqr(df, multiplier=3.0):
    """
    Conservative IQR outlier removal (3× multiplier) — only removes
    extreme values, preserving natural agronomic variance.
    """
    numeric_cols = df.select_dtypes(include='number').columns
    before = len(df)

    for col in numeric_cols:
        Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        IQR = Q3 - Q1
        lo, hi = Q1 - multiplier * IQR, Q3 + multiplier * IQR
        n_out = df[(df[col] < lo) | (df[col] > hi)].shape[0]
        if n_out:
            df = df[(df[col] >= lo) & (df[col] <= hi)]
            print(f"[INFO] '{col}': removed {n_out} outliers  bounds=[{lo:.2f}, {hi:.2f}]")

    print(f"[INFO] Total rows removed by outlier filter: {before - len(df)}")
    return df


def drop_irrelevant_columns(df):
    drop_candidates = ['Unnamed: 0', 'ID', 'id', 'index', 'sl_no', 'serial']
    to_drop = [c for c in drop_candidates if c in df.columns]
    if to_drop:
        df.drop(columns=to_drop, inplace=True)
        print(f"[INFO] Dropped irrelevant columns: {to_drop}")
    return df


def check_correlations(df):
    """Prints feature–target correlations so we can verify real signal exists."""
    target = 'Yield (tons/hectare)'
    if target not in df.columns:
        return
    numeric = df.select_dtypes(include='number')
    corr = numeric.corr()[target].drop(target).sort_values(key=abs, ascending=False)
    print("\n[INFO] Feature correlations with Yield:")
    print(corr.round(4).to_string())
    print()


def clean_data(df):
    inspect_data(df)
    df = standardise_columns(df)
    df = handle_missing_values(df)
    df = remove_duplicates(df)
    df = remove_outliers_iqr(df)
    df = drop_irrelevant_columns(df)
    check_correlations(df)
    print(f"[INFO] Final cleaned shape: {df.shape}")
    return df


def save_data(df, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"[INFO] Saved → {output_path}")


if __name__ == "__main__":
    BASE_DIR          = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    RAW_DATA_PATH     = os.path.join(BASE_DIR, 'Data', 'raw_data', 'Crop_yield_soil_weather.csv')
    CLEANED_DATA_PATH = os.path.join(BASE_DIR, 'Data', 'cleaned_data', 'cleaned_data.csv')

    df = load_data(RAW_DATA_PATH)
    if df is not None:
        df_cleaned = clean_data(df)
        save_data(df_cleaned, CLEANED_DATA_PATH)