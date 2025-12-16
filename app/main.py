from typing import List
from fastapi import FastAPI, Depends, HTTPException
from datetime import datetime

from sqlmodel import select
from .predict import router as predict_router, load_artifacts
# app/main.py — imports near top
from .db import init_db, get_session
from .models import Telematics, Prediction   # add Prediction
from .schema import TelematicsIn, TelematicsOut
from .predict import predict_features       # import the helper
import json

from .models import Telematics, Prediction
from .schema import TelematicsOut, PredictionOut
from sqlmodel import select
from typing import List

from .db import init_db, get_session
from .models import Telematics
from .schema import TelematicsIn, TelematicsOut
from agents.bus import EVENT_QUEUE
# near other imports in app/main.py
from agents.manager import start_agents, stop_agents
from agents.bus import EVENT_QUEUE
import asyncio


app = FastAPI(title="PredictoMotive - Phase 1")

@app.on_event("startup")
async def startup_event():
    # existing init_db() or model loads...
    # start agents
    asyncio.create_task(start_agents())
    print("Agents started")


@app.on_event("startup")
def on_startup():
    init_db()

@app.post("/ingest")
async def ingest(telem: TelematicsIn, session=Depends(get_session)):
    # basic validation
    if not telem.vehicle_id:
        raise HTTPException(status_code=400, detail="vehicle_id is required")

    # Persist telematics row (same as before)
    db_row = Telematics(
        vehicle_id=telem.vehicle_id,
        timestamp=telem.timestamp,
        speed=telem.speed,
        rpm=telem.rpm,
        coolant_temp=telem.coolant_temp,
        vibration=telem.vibration,
        engine_load=telem.engine_load,
        fuel_level=telem.fuel_level,
        error_codes=telem.error_codes,
    )
    session.add(db_row)
    session.commit()
    session.refresh(db_row)

    # Build features dict for the prediction agent (adapt keys to your model)
    features = {
        "Vibration_Amplitude": telem.vibration if telem.vibration is not None else 0.0,
        "RMS_Vibration": telem.vibration if telem.vibration is not None else 0.0,
        "Vibration_Frequency": getattr(telem, "vibration_frequency", 0.0),
        "Surface_Temperature": telem.coolant_temp if telem.coolant_temp is not None else 0.0,
        "Exhaust_Temperature": getattr(telem, "exhaust_temperature", 0.0),
        "Acoustic_dB": getattr(telem, "acoustic_db", 0.0),
        "Acoustic_Frequency": getattr(telem, "acoustic_frequency", 0.0),
        "Intake_Pressure": getattr(telem, "intake_pressure", 0.0),
        "Exhaust_Pressure": getattr(telem, "exhaust_pressure", 0.0),
        "Frequency_Band_Energy": getattr(telem, "frequency_band_energy", 0.0),
        "Amplitude_Mean": getattr(telem, "amplitude_mean", 0.0),
    }

    # Publish event for agents to consume
    # NOTE: event includes telem_id and timestamp which agents expect
    await EVENT_QUEUE.put({
        "type": "telem_ingest",
        "telem_id": db_row.id,
        "timestamp": db_row.timestamp,
        "payload": {
            "vehicle_id": db_row.vehicle_id,
            "features": features,
            # you can include full raw telem if useful:
            # "raw": telem.dict()
        }
    })

    # Optionally: return enriched immediate response (DB telem only).
    # Agents will run asynchronously — their outputs (prediction, explanation)
    # will be stored into DB and available via /vehicle/{id}/predictions
    return {"status": "accepted", "telematics": db_row}
# @app.post("/ingest")
# async def ingest(telem: TelematicsIn, session=Depends(get_session)):
#     # Simple validation
#     if not telem.vehicle_id:
#         raise HTTPException(status_code=400, detail="vehicle_id is required")

#     # Create and persist telematics row
#     db_row = Telematics(
#         vehicle_id=telem.vehicle_id,
#         timestamp=telem.timestamp,
#         speed=telem.speed,
#         rpm=telem.rpm,
#         coolant_temp=telem.coolant_temp,
#         vibration=telem.vibration,
#         engine_load=telem.engine_load,
#         fuel_level=telem.fuel_level,
#         error_codes=telem.error_codes,
#     )
#     session.add(db_row)
#     session.commit()
#     session.refresh(db_row)

#     # Build feature dict expected by model (names must match artifacts/feature_names.txt)
#     # IMPORTANT: The feature names in your artifacts must match these keys
#     features = {
#         "Vibration_Amplitude": telem.vibration if telem.vibration is not None else 0.0,
#         "RMS_Vibration": telem.vibration if telem.vibration is not None else 0.0,  # if you don't have separate RMS field, use vibration as placeholder
#         "Vibration_Frequency": getattr(telem, "vibration_frequency", 0.0),
#         "Surface_Temperature": telem.coolant_temp if telem.coolant_temp is not None else 0.0,
#         "Exhaust_Temperature": getattr(telem, "exhaust_temperature", 0.0),
#         "Acoustic_dB": getattr(telem, "acoustic_db", 0.0),
#         "Acoustic_Frequency": getattr(telem, "acoustic_frequency", 0.0),
#         "Intake_Pressure": getattr(telem, "intake_pressure", 0.0),
#         "Exhaust_Pressure": getattr(telem, "exhaust_pressure", 0.0),
#         "Frequency_Band_Energy": getattr(telem, "frequency_band_energy", 0.0),
#         "Amplitude_Mean": getattr(telem, "amplitude_mean", 0.0),
#     }
#     await EVENT_QUEUE.put({
#     "type": "telem_ingest",
#     "telem_id": db_row.id,
#     "timestamp": db_row.timestamp,
#     "payload": {
#         "vehicle_id": db_row.vehicle_id,
#         # include the features your agents expect:
#         **features
#     }
# })

#     # If your TelematicsIn schema already contains these exact features, you can instead
#     # call features = telem.dict() filtered by artifact feature_names.

#     # Call the internal prediction helper (catch errors gracefully)
#     try:
#         pred = predict_features(features)
#     except Exception as e:
#         # If prediction fails, still return telematics row but log error
#         pred = {"error": str(e)}

#     # Persist prediction row
#     try:
#         explanation_json = json.dumps(pred.get("top_contributors", []))
#         pred_row = Prediction(
#             telematics_id=db_row.id,
#             vehicle_id=db_row.vehicle_id,
#             predicted_class=int(pred.get("predicted_class", -1)) if isinstance(pred.get("predicted_class", None), (int, float)) else -1,
#             probability=float(pred.get("probability", 0.0)) if isinstance(pred.get("probability", None), (int, float)) else 0.0,
#             risk_level=pred.get("risk_level", "Unknown") if isinstance(pred.get("risk_level", None), str) else "Unknown",
#             explanation=explanation_json,
#             created_at=datetime.utcnow()
#         )
#         session.add(pred_row)
#         session.commit()
#         session.refresh(pred_row)
#     except Exception as e:
#         # log but don't fail the request
#         print("Failed to persist prediction:", e)

#     # Return enriched response (telematics + prediction)
#     return {
#         "telematics": db_row.dict(),
#         "prediction": pred
#     }



@app.get("/vehicle/{vehicle_id}/latest", response_model=TelematicsOut)
def latest(vehicle_id: str, session=Depends(get_session)):
    statement = (
    select(Telematics)
    .where(Telematics.vehicle_id == vehicle_id)
    .order_by(Telematics.timestamp.desc())
    .limit(1)
    )
    result = session.exec(statement).first()
    if not result:
        raise HTTPException(status_code=404, detail="No data for vehicle")
        return result


@app.get("/vehicle/{vehicle_id}/history", response_model=List[TelematicsOut])
def history(vehicle_id: str, limit: int = 100, session=Depends(get_session)):
    statement = (
    select(Telematics)
    .where(Telematics.vehicle_id == vehicle_id)
    .order_by(Telematics.timestamp.desc())
    .limit(limit)
    )
    results = session.exec(statement).all()
    return results

@app.on_event("startup")
def on_startup():
    init_db()
    # load model artifacts and create SHAP explainer once
    try:
        load_artifacts()
        print("Model artifacts + SHAP explainer loaded at startup.")
    except Exception as e:
        print("Warning: failed to load artifacts at startup:", e)

app.include_router(predict_router, prefix="/api")

@app.get("/vehicle/{vehicle_id}/predictions", response_model=List[PredictionOut])
def get_vehicle_predictions(vehicle_id: str, limit: int = 20, session=Depends(get_session)):
    """
    Return the most recent `limit` predictions for a vehicle (default 20).
    """
    stmt = (
        select(Prediction)
        .where(Prediction.vehicle_id == vehicle_id)
        .order_by(Prediction.created_at.desc())
        .limit(limit)
    )
    results = session.exec(stmt).all()
    for r in results:
        if r.explanation:
            try:
                parsed = json.loads(r.explanation)
                # assign parsed list back so the response contains structured JSON
                r.explanation = parsed
            except Exception:
                # if parsing fails, leave the original string (fallback)
                pass

    # SQLModel objects are pydantic-compatible; directly return them
    return results