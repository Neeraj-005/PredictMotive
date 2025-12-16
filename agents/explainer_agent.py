# agents/explainer_agent.py
import asyncio
from .bus import EVENT_QUEUE
from .llm import llm_generate
import json

class ExplainerAgent:
    """
    Converts prediction + SHAP contributions into a short natural-language message.
    """
    def __init__(self, name="explainer"):
        self.name = name

    async def run(self):
        while True:
            evt = await EVENT_QUEUE.get()
            try:
                if evt.get("type") != "prediction_ready":
                    EVENT_QUEUE.put_nowait(evt)
                    await asyncio.sleep(0.01)
                    continue

                payload = evt["payload"]
                pred = payload.get("prediction", {})
                sc = pred.get("predicted_class", None)
                prob = pred.get("probability", None)
                top = pred.get("top_contributors", [])

                # Build a short prompt for the LLM
                prompt = (
                    f"Vehicle {payload.get('vehicle_id')} prediction summary:\n"
                    f"- predicted_class: {sc}\n- probability: {prob}\n"
                    f"- top contributors: {json.dumps(top)}\n\n"
                    "Write a concise, user-friendly explanation (2-3 sentences) of the issue and "
                    "suggest likely next actions (like check cooling system, schedule workshop)."
                )
                text = llm_generate(prompt)
                # publish explanation event
                await EVENT_QUEUE.put({
                    "type": "explanation_ready",
                    "payload": {
                        "vehicle_id": payload.get("vehicle_id"),
                        "telem_id": payload.get("telem_id"),
                        "prediction": pred,
                        "explanation_text": text,
                        "timestamp": payload.get("timestamp")
                    }
                })
            except Exception as e:
                print("ExplainerAgent error:", e)
            finally:
                await asyncio.sleep(0.01)
