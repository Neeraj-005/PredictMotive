# agents/ueba_agent.py
import asyncio
from .bus import EVENT_QUEUE
from collections import defaultdict

class UEBAAgent:
    """
    Tracks admin/operator actions or unusual ingestion patterns to detect suspicious behaviour.
    For demo, it detects many ingests from the same IP/vehicle in short time.
    """
    def __init__(self):
        self.name = "ueba"
        self.counter = defaultdict(list)  # vehicle_id -> list of timestamps

    async def run(self):
        while True:
            evt = await EVENT_QUEUE.get()
            try:
                if evt.get("type") != "telem_ingest":
                    EVENT_QUEUE.put_nowait(evt)
                    await asyncio.sleep(0.01)
                    continue

                v = evt["payload"].get("vehicle_id")
                ts = evt.get("timestamp")
                if v is None:
                    continue
                self.counter[v].append(ts)

                # if > 30 events in last minute, alert
                now = ts
                window = [t for t in self.counter[v] if (now - t).total_seconds() < 60]
                self.counter[v] = window
                if len(window) > 30:
                    await EVENT_QUEUE.put({
                        "type": "ueba_alert",
                        "payload": {
                            "vehicle_id": v,
                            "reason": "high_ingest_rate",
                            "count": len(window)
                        }
                    })
            except Exception as e:
                print("UEBAAgent error:", e)
            finally:
                await asyncio.sleep(0.01)
