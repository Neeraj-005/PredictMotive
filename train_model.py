# train_model.py  -- UPDATED
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
import xgboost as xgb
import joblib
import shap
import sys
import os

# Try to import SMOTE (optional). If missing, continue without it.
try:
    from imblearn.over_sampling import SMOTE
    HAS_SMOTE = True
except Exception:
    HAS_SMOTE = False

# ========== CONFIG ==========
DATA_PATH = "data.csv"       # <- point to your CSV file
TARGET_COL = "Engine_Condition"
MODEL_PATH = "artifacts/model.joblib"
SCALER_PATH = "artifacts/scaler.joblib"
FEATURES_PATH = "artifacts/feature_names.txt"
RANDOM_STATE = 42
# ============================

def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    return df

def main():
    df = load_data()
    if TARGET_COL not in df.columns:
        print(f"Error: target column '{TARGET_COL}' not found in CSV.", file=sys.stderr)
        sys.exit(1)

    df = df.dropna(subset=[TARGET_COL])

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL].astype(int)

    feature_names = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    # Optionally apply SMOTE to handle imbalance
    if HAS_SMOTE:
        print("SMOTE detected, applying oversampling to training data...")
        sm = SMOTE(random_state=RANDOM_STATE)
        X_train_res, y_train_res = sm.fit_resample(X_train, y_train)
    else:
        print("imblearn.SMOTE not installed — continuing WITHOUT oversampling.")
        X_train_res, y_train_res = X_train.copy(), y_train.copy()

    # Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_res)
    X_test_scaled = scaler.transform(X_test)

    # XGBoost classifier (no deprecated params)
    model = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    # Fast grid search
    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [3, 6],
        "learning_rate": [0.1, 0.01]
    }

    print("Starting GridSearchCV...")
    cv = GridSearchCV(model, param_grid, cv=3, scoring="f1_macro", verbose=1, n_jobs=-1)
    cv.fit(X_train_scaled, y_train_res)

    best_model = cv.best_estimator_
    print("Best params:", cv.best_params_)

    preds = best_model.predict(X_test_scaled)
    probs = best_model.predict_proba(X_test_scaled)
    print("Classification report:")
    print(classification_report(y_test, preds, digits=4))

    os.makedirs("artifacts", exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    with open(FEATURES_PATH, "w") as f:
        for col in feature_names:
            f.write(col + "\n")

    print("Saved model ->", MODEL_PATH)
    print("Saved scaler ->", SCALER_PATH)
    print("Saved feature list ->", FEATURES_PATH)

    # ---------------------------
    # Robust SHAP summary (safe for multiclass and different shapes)
    # ---------------------------
    try:
        print("Computing SHAP summary (this may take a moment)...")
        explainer = shap.TreeExplainer(best_model)
        shap_values = explainer.shap_values(X_train_scaled)  # could be list or ndarray

        # Normalize shap_values into a list of arrays shaped (n_samples, n_features)
        if isinstance(shap_values, list):
            arrs = [np.asarray(s) for s in shap_values]
        else:
            arrs = [np.asarray(shap_values)]

        # Ensure each array has shape (n_samples, n_features)
        # If explainer returned per-class single-row arrays (rare), attempt to reshape
        n_features = X_train_scaled.shape[1]
        normalized = []
        for a in arrs:
            if a.ndim == 1:
                # single sample? expand dims
                a = a.reshape(1, -1)
            if a.shape[1] != n_features:
                # try to reshape - fallback: skip this array
                print("Warning: encountered shap array with unexpected feature dim; skipping that array.")
                continue
            normalized.append(a)

        if len(normalized) == 0:
            raise ValueError("No valid SHAP arrays produced.")

        # compute mean absolute SHAP per class, then average across classes
        per_class_mean_abs = [np.mean(np.abs(a), axis=0) for a in normalized]  # list of (n_features,)
        mean_abs_shap = np.mean(np.vstack(per_class_mean_abs), axis=0)  # (n_features,)

        top_idx = np.argsort(-mean_abs_shap)[:10]
        print("Top features (by mean abs SHAP):")
        for i in top_idx:
            ii = int(i)
            print(f"  {feature_names[ii]} -> {mean_abs_shap[ii]:.6f}")

    except Exception as e:
        print("Warning: SHAP summary computation skipped due to error:", e)

if __name__ == "__main__":
    main()
