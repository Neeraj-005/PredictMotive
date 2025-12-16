# agents/oem_agent.py
import asyncio
from .bus import EVENT_QUEUE
from collections import defaultdict
import time

class OEMInsightsAgent:
    """
    Aggregates predictions into lightweight in-memory stats.
    In production, this would write to a timeseries DB or analytics store.
    """
    def __init__(self):
        self.name = "oem"
        self.counts = defaultdict(int)
        self.last_flush = time.time()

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
                label = pred.get("predicted_class")
                self.counts[label] += 1

                # every 60s flush summary to file for now (or push to DB)
                if time.time() - self.last_flush > 60:
                    with open("oem_summary.json", "w") as f:
                        import json
                        json.dump({"counts": dict(self.counts)}, f, indent=2)
                    self.last_flush = time.time()

            except Exception as e:
                print("OEMInsightsAgent error:", e)
            finally:
                await asyncio.sleep(0.01)
