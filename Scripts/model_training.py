# Scripts/model_training.py
# 5 models: Linear Regression, Decision Tree, KNN, Random Forest, Gradient Boosting
# Primary metrics: MAE, MSE, RMSE, MAPE, R², Adjusted R², MBE, EVS

import pandas as pd
import numpy as np
from sklearn.linear_model    import LinearRegression
from sklearn.tree            import DecisionTreeRegressor
from sklearn.neighbors       import KNeighborsRegressor
from sklearn.ensemble        import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics         import (mean_absolute_error, mean_squared_error,
                                     r2_score)
from sklearn.model_selection import cross_val_score
import joblib, os, sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from feature_analysis import feature_engineering, split_and_scale, load_data


def get_models():
    return {
        "Linear Regression": LinearRegression(fit_intercept=True, n_jobs=-1),
        "Decision Tree": DecisionTreeRegressor(
            max_depth=10, min_samples_split=10,
            min_samples_leaf=5, random_state=42),
        "KNN": KNeighborsRegressor(
            n_neighbors=7, weights="distance",
            metric="euclidean", n_jobs=-1),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=None,
            min_samples_split=5, min_samples_leaf=5,
            max_features="sqrt", random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.05, max_depth=4,
            min_samples_leaf=5, subsample=0.8, random_state=42),
    }


def compute_baseline(y_train, y_test):
    y_pred = np.full(len(y_test), y_train.mean())
    mae    = mean_absolute_error(y_test, y_pred)
    rmse   = np.sqrt(mean_squared_error(y_test, y_pred))
    r2     = r2_score(y_test, y_pred)
    print(f"\n  📏 Baseline (predict mean = {y_train.mean():.4f})")
    print(f"     MAE={mae:.4f}  RMSE={rmse:.4f}  R²={r2:.4f}")
    return {"MAE": mae, "RMSE": rmse, "R2": r2}


def train_all_models(models, X_train, y_train):
    trained = {}
    for name, model in models.items():
        print(f"  ⏳ Training: {name:<25}", end="", flush=True)
        model.fit(X_train, y_train)
        trained[name] = model
        print("✅ done")
    return trained


def cross_validate_all(models, X_train, y_train, cv=5):
    print(f"\n{'─'*62}")
    print(f"  {cv}-FOLD CROSS-VALIDATION  (MAE + R²)")
    print(f"{'─'*62}")
    rows = []
    for name, model in models.items():
        mae_scores = -cross_val_score(model, X_train, y_train,
                                      cv=cv, scoring="neg_mean_absolute_error", n_jobs=-1)
        r2_scores  =  cross_val_score(model, X_train, y_train,
                                      cv=cv, scoring="r2", n_jobs=-1)
        print(f"  {name:<22}  CV MAE: {mae_scores.mean():.4f} ±{mae_scores.std():.4f}"
              f"  |  CV R²: {r2_scores.mean():.4f} ±{r2_scores.std():.4f}")
        rows.append({"Model": name,
                     "CV MAE": round(mae_scores.mean(), 4),
                     "CV R²" : round(r2_scores.mean(),  4)})
    print(f"{'─'*62}\n")
    return pd.DataFrame(rows).set_index("Model").sort_values("CV MAE")


TARGET = 'yeild'


def compute_all_metrics(y_test, y_pred):
    """Only MAE, RMSE, R², MAPE as requested."""
    mae  = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2   = r2_score(y_test, y_pred)

    non_zero = y_test != 0
    mape = (np.mean(np.abs((y_test[non_zero] - y_pred[non_zero])
                           / y_test[non_zero])) * 100
            if non_zero.any() else float("nan"))

    return {
        "MAE"  : round(mae,  4),
        "RMSE" : round(rmse, 4),
        "R²"   : round(r2,   4),
        "MAPE%": round(mape, 2),
    }


def evaluate_all_models(models, X_test, y_test, baseline, feature_names=None):
    rows = []

    for name, model in models.items():
        y_pred  = model.predict(X_test)
        metrics = compute_all_metrics(y_test, np.array(y_pred))
        metrics["Model"]        = name
        metrics["vs Baseline%"] = round(
            (baseline["MAE"] - metrics["MAE"]) / baseline["MAE"] * 100, 2)
        rows.append(metrics)

    results_df = pd.DataFrame(rows).set_index("Model").sort_values("MAE")

    medals = ["🥇", "🥈", "🥉", "  ", "  "]
    print(f"\n{'═'*72}")
    print("  MODEL COMPARISON — TEST SET  (ranked by MAE)")
    print(f"{'═'*72}")
    print(f"  {'Model':<22} {'MAE':>8} {'RMSE':>8} {'R²':>8} {'MAPE%':>8} {'vs Base':>10}")
    print(f"  {'─'*22} {'─'*8} {'─'*8} {'─'*8} {'─'*8} {'─'*10}")

    b = baseline
    print(f"  {'[Baseline]':<22} {b['MAE']:>8.4f} {b['RMSE']:>8.4f} "
          f"{b['R2']:>8.4f} {'—':>8} {'0.00%':>10}")

    for i, (mname, row) in enumerate(results_df.iterrows()):
        flag = "✅" if row["vs Baseline%"] > 0 else "❌"
        sign = "+" if row["vs Baseline%"] > 0 else ""
        print(f"  {medals[i]} {mname:<20} "
              f"{row['MAE']:>8.4f} {row['RMSE']:>8.4f} "
              f"{row['R²']:>8.4f} {row['MAPE%']:>7.2f}% "
              f"{flag}{sign}{row['vs Baseline%']:>6.2f}%")
    print(f"{'═'*72}\n")

    # Feature importances for tree models
    if feature_names is not None:
        for name in ["Random Forest", "Gradient Boosting", "Decision Tree"]:
            if name in models and hasattr(models[name], "feature_importances_"):
                imp   = pd.Series(models[name].feature_importances_, index=feature_names)
                top10 = imp.nlargest(10)
                print(f"  📊 Top-10 Importances — {name}:")
                for feat, val in top10.items():
                    bar = "█" * int(val * 60)
                    print(f"     {feat:<30} {val:.4f}  {bar}")
                print()

    return results_df


def select_best_model(trained_models, results_df):
    best_name  = results_df["MAE"].idxmin()
    best_model = trained_models[best_name]
    print(f"  🏆 Best model: {best_name}  "
          f"(MAE={results_df.loc[best_name,'MAE']:.4f}  "
          f"R²={results_df.loc[best_name,'R²']:.4f})")
    return best_name, best_model


def save_all_models(trained_models, base_dir):
    models_dir = os.path.join(base_dir, "Data", "artifacts", "models")
    os.makedirs(models_dir, exist_ok=True)
    for name, model in trained_models.items():
        fname = name.replace(" ", "_").lower() + ".pkl"
        joblib.dump(model, os.path.join(models_dir, fname))
        print(f"  [SAVED] {fname}")
    manifest = pd.DataFrame({"model_name": list(trained_models.keys())})
    manifest.to_csv(os.path.join(models_dir, "model_manifest.csv"), index=False)


def save_best_model(model, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    joblib.dump(model, output_path)
    print(f"  [SAVED] Best model → {output_path}")


if __name__ == "__main__":
    BASE_DIR          = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    CLEANED_DATA_PATH = os.path.join(BASE_DIR, 'Data', 'cleaned_data', 'cleaned_data.csv')
    ARTIFACTS_DIR     = os.path.join(BASE_DIR, 'Data', 'artifacts')
    MODEL_SAVE_PATH   = os.path.join(BASE_DIR, 'model.pkl')

    df = load_data(CLEANED_DATA_PATH)
    if df is None:
        raise SystemExit("❌ Run Data_cleaning.py first.")

    X, y          = feature_engineering(df)
    feature_names = list(X.columns)
    X_train, X_test, y_train, y_test, scaler = split_and_scale(X, y)

    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    joblib.dump(scaler,        os.path.join(ARTIFACTS_DIR, 'scaler.pkl'))
    joblib.dump(feature_names, os.path.join(ARTIFACTS_DIR, 'feature_columns.pkl'))
    print("[INFO] Scaler and feature columns saved.\n")

    print("=" * 62)
    print("  STEP 1 — BASELINE"); print("=" * 62)
    baseline = compute_baseline(y_train, y_test)

    print("\n" + "=" * 62)
    print("  STEP 2 — TRAINING 5 MODELS"); print("=" * 62)
    models         = get_models()
    trained_models = train_all_models(models, X_train, y_train)

    print("\n  STEP 3 — CROSS-VALIDATION")
    cross_validate_all(trained_models, X_train, y_train, cv=5)

    print("  STEP 4 — TEST SET EVALUATION")
    results_df = evaluate_all_models(trained_models, X_test, y_test,
                                     baseline=baseline,
                                     feature_names=feature_names)

    results_csv = os.path.join(ARTIFACTS_DIR, 'model_comparison.csv')
    results_df.to_csv(results_csv)
    print(f"  [INFO] Comparison saved → {results_csv}\n")

    print("  STEP 5 — SAVING ALL MODELS")
    save_all_models(trained_models, BASE_DIR)

    print("\n  STEP 6 — SELECTING BEST MODEL")
    best_name, best_model = select_best_model(trained_models, results_df)
    save_best_model(best_model, MODEL_SAVE_PATH)

    print(f"\n✅ Done! '{best_name}' saved as model.pkl")