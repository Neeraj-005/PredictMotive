# app/predict.py  (startup explainer version)
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Dict, List
import joblib
import numpy as np
import pandas as pd
import os

# app/predict.py (append near top or bottom)
import json
from typing import Dict, Any

def predict_features(features: Dict[str, float]) -> Dict[str, Any]:
    """
    Predict given a features dict (feature name -> numeric value).
    Returns a dict with keys: predicted_class, probability, risk_level, top_contributors (list).
    """
    global _model, _scaler, _feature_names, _explainer
    if _model is None or _scaler is None or not _feature_names:
        raise RuntimeError("Model artifacts not loaded")

    # Validate required features
    missing = [f for f in _feature_names if f not in features]
    if missing:
        raise ValueError(f"Missing features: {missing}")

    # Build DataFrame row to preserve column names for scaler
    row = pd.DataFrame([[features[f] for f in _feature_names]], columns=_feature_names)

    # Transform (try DataFrame first)
    try:
        Xs = _scaler.transform(row)
    except Exception:
        Xs = _scaler.transform(row.values)

    probs = _model.predict_proba(Xs)[0]
    pred = int(np.argmax(probs))
    prob = float(probs[pred])

    top_contribs = []
    if _explainer is not None:
        try:
            shap_vals = _explainer.shap_values(Xs)
            # Normalize shapes robustly (similar logic as in request handler)
            n_features = len(_feature_names)
            shap_for_class = None
            if isinstance(shap_vals, list):
                arr = np.asarray(shap_vals[pred])
                if arr.ndim == 2 and arr.shape[0] >= 1 and arr.shape[1] == n_features:
                    shap_for_class = arr[0]
                elif arr.ndim == 1 and arr.shape[0] == n_features:
                    shap_for_class = arr
                else:
                    shap_for_class = np.asarray(arr).reshape(-1)[:n_features]
            else:
                arr = np.asarray(shap_vals)
                shap_for_class = arr.reshape(-1)[:n_features]
            shap_for_class = np.asarray(shap_for_class, dtype=float).reshape(-1)[:n_features]
            idx = np.argsort(-np.abs(shap_for_class))[:5]
            top_contribs = [{"feature": _feature_names[int(i)], "value": float(shap_for_class[int(i)])} for i in idx]
        except Exception:
            top_contribs = []

    return {
        "predicted_class": pred,
        "probability": round(prob, 4),
        "risk_level": LABEL_TO_RISK.get(pred, "Unknown"),
        "top_contributors": top_contribs,
    }


router = APIRouter()

# Config: artifact locations
MODEL_PATH = os.getenv("MODEL_PATH", "artifacts/model.joblib")
SCALER_PATH = os.getenv("SCALER_PATH", "artifacts/scaler.joblib")
FEATURES_PATH = os.getenv("FEATURES_PATH", "artifacts/feature_names.txt")

# Globals filled at startup
_model = None
_scaler = None
_feature_names = []
_explainer = None

def load_artifacts():
    global _model, _scaler, _feature_names, _explainer
    _model = joblib.load(MODEL_PATH)
    _scaler = joblib.load(SCALER_PATH)
    with open(FEATURES_PATH, "r") as f:
        _feature_names = [l.strip() for l in f.readlines() if l.strip()]

    # Create a single TreeExplainer once (import here so app import is safe)
    try:
        import shap
        _explainer = shap.TreeExplainer(_model)
    except Exception as e:
        # If explainer fails, set to None and continue (we'll return no contributions)
        _explainer = None
        print("Warning: SHAP explainer not created at startup:", e)

class PredictRequest(BaseModel):
    features: Dict[str, float]

class FeatureContribution(BaseModel):
    feature: str
    value: float

class PredictResponse(BaseModel):
    predicted_class: int
    probability: float
    risk_level: str
    top_contributors: List[FeatureContribution]

LABEL_TO_RISK = {0: "Normal", 1: "Warning", 2: "Critical"}

# inside app/predict.py — replace the current predict(...) implementation with this

@router.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    global _model, _scaler, _feature_names, _explainer
    if _model is None or _scaler is None or not _feature_names:
        raise HTTPException(status_code=500, detail="Model artifacts not loaded. Ensure app started after training.")

    # validate presence of features
    missing = [f for f in _feature_names if f not in req.features]
    if missing:
        raise HTTPException(status_code=400, detail=f"Missing features: {missing}")

    # build a DataFrame row (preserves column names so scaler won't warn)
    row = pd.DataFrame([[req.features[f] for f in _feature_names]], columns=_feature_names)

    # Use DataFrame directly (not .values) so scaler sees the column names it expects
    try:
        Xs = _scaler.transform(row)   # <- pass DataFrame instead of numpy array
    except Exception:
        # fallback to numpy array transform if transform(row) fails
        Xs = _scaler.transform(row.values)

    probs = _model.predict_proba(Xs)[0]
    pred = int(np.argmax(probs))
    prob = float(probs[pred])

    top_contribs = []
    if _explainer is not None:
        try:
            # compute shap values for this input
            shap_vals = _explainer.shap_values(Xs)

            # Normalize shap_vals into a 1D array shap_for_class of length n_features
            shap_for_class = None
            n_features = len(_feature_names)

            # Case A: shap_vals is a list (one array per class)
            if isinstance(shap_vals, list):
                arr = np.asarray(shap_vals[pred])  # (n_samples, n_features) expected
                if arr.ndim == 2 and arr.shape[0] >= 1 and arr.shape[1] == n_features:
                    shap_for_class = arr[0]
                elif arr.ndim == 1 and arr.shape[0] == n_features:
                    shap_for_class = arr  # already 1D per-feature
                else:
                    # try to flatten sensible axis
                    shap_for_class = np.asarray(arr).reshape(-1)[:n_features]

            else:
                # shap_vals is ndarray. try known shapes
                arr = np.asarray(shap_vals)
                if arr.ndim == 3:
                    # shape maybe (n_samples, n_classes, n_features) OR (n_classes, n_samples, n_features)
                    if arr.shape[0] == 1 and arr.shape[-1] == n_features:
                        # (1, n_classes, n_features) or (1, n_features, ???)
                        shap_for_class = arr[0, pred, :] if arr.shape[1] > pred else arr[0, -1, :]
                    elif arr.shape[1] == 1 and arr.shape[-1] == n_features:
                        shap_for_class = arr[0, pred, :]
                    elif arr.shape[2] == n_features and arr.shape[0] >= 1:
                        # assume (n_samples, n_features, ?) -> try first row then flatten / slice
                        shap_for_class = arr[0].reshape(-1)[:n_features]
                    else:
                        shap_for_class = arr.reshape(-1)[:n_features]
                elif arr.ndim == 2:
                    # (n_samples, n_features)
                    if arr.shape[0] >= 1 and arr.shape[1] == n_features:
                        shap_for_class = arr[0]
                    else:
                        shap_for_class = arr.reshape(-1)[:n_features]
                elif arr.ndim == 1:
                    shap_for_class = arr[:n_features]
                else:
                    shap_for_class = arr.reshape(-1)[:n_features]

            # Ensure we have a numeric 1-D array of length n_features
            shap_for_class = np.asarray(shap_for_class, dtype=float).reshape(-1)[:n_features]

            # pick top contributors by absolute magnitude
            idx = np.argsort(-np.abs(shap_for_class))[:5]
            top_contribs = [{"feature": _feature_names[int(i)], "value": float(shap_for_class[int(i)])} for i in idx]

        except Exception as e:
            # log for debugging, but still return prediction
            print("SHAP explain failed at request (robust handler):", e)

    return {
        "predicted_class": pred,
        "probability": round(prob, 4),
        "risk_level": LABEL_TO_RISK.get(pred, "Unknown"),
        "top_contributors": top_contribs
    }

