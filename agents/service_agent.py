# agents/service_agent.py
import asyncio
from typing import Dict, Any
from .bus import EVENT_QUEUE
import random
import datetime

# Example workshop pool (in production replace with DB/third-party)
WORKSHOPS = [
    {"id": "WS001", "name": "RapidAuto Garage", "eta_mins": 30},
    {"id": "WS002", "name": "CityService Center", "eta_mins": 45},
    {"id": "WS003", "name": "ProMechanics", "eta_mins": 60},
]

class ServicePlanningAgent:
    """
    Suggests a workshop and timeslot when a critical/warning prediction occurs.
    """
    def __init__(self, name="service"):
        self.name = name

    async def run(self):
        while True:
            evt = await EVENT_QUEUE.get()
            try:
                if evt.get("type") != "explanation_ready":
                    EVENT_QUEUE.put_nowait(evt)
                    await asyncio.sleep(0.01)
                    continue

                payload = evt["payload"]
                pred = payload.get("prediction", {})
                risk = pred.get("risk_level", "Normal")
                if risk == "Normal":
                    continue  # no plan needed

                # Simple scoring for candidate workshops
                candidate = random.choice(WORKSHOPS)
                now = datetime.datetime.utcnow()
                suggested_time = now + datetime.timedelta(minutes=candidate["eta_mins"] + 60)  # +60 min buffer
                suggestion = {
                    "workshop_id": candidate["id"],
                    "workshop_name": candidate["name"],
                    "suggested_time": suggested_time.isoformat(),
                    "notes": f"Suggested due to risk={risk} (prob={pred.get('probability')})"
                }

                await EVENT_QUEUE.put({
                    "type": "service_planned",
                    "payload": {
                        "vehicle_id": payload.get("vehicle_id"),
                        "telem_id": payload.get("telem_id"),
                        "prediction": pred,
                        "suggestion": suggestion,
                        "explanation_text": payload.get("explanation_text"),
                        "timestamp": payload.get("timestamp")
                    }
                })
            except Exception as e:
                print("ServicePlanningAgent error:", e)
            finally:
                await asyncio.sleep(0.01)
