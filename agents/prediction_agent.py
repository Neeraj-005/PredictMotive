# agents/prediction_agent.py
import asyncio
from typing import Dict, Any
from .bus import EVENT_QUEUE

# import your project helper (adjust path if necessary)
from app.predict import predict_features

class PredictionAgent:
    """
    Listens to anomaly or telematics events and runs the model (synchronously via predict_features).
    Stores result by emitting 'prediction_ready' event (app layer persists to DB in ingest currently).
    """
    def __init__(self, name="predict"):
        self.name = name

    async def run(self):
        while True:
            evt = await EVENT_QUEUE.get()
            try:
                if evt.get("type") not in ("telem_ingest", "anomaly_detected"):
                    # requeue for others
                    EVENT_QUEUE.put_nowait(evt)
                    await asyncio.sleep(0.01)
                    continue

                payload = evt["payload"]
                features = payload.get("features") or payload.get("data") or payload
                # ensure expected keys present — prediction helper will raise if missing
                try:
                    pred = predict_features(features)
                except Exception as e:
                    pred = {"error": str(e)}

                # publish prediction result for other agents and for DB persistence if needed
                await EVENT_QUEUE.put({
                    "type": "prediction_ready",
                    "payload": {
                        "vehicle_id": payload.get("vehicle_id"),
                        "telem_id": evt.get("telem_id"),
                        "prediction": pred,
                        "timestamp": evt.get("timestamp")
                    }
                })
            except Exception as e:
                print("PredictionAgent error:", e)
            finally:
                await asyncio.sleep(0.01)
