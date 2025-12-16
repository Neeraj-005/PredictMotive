# agents/monitor.py
import asyncio
import math
from typing import Dict, Any
from .bus import EVENT_QUEUE

class MonitoringAgent:
    """
    Watches telematics ingestion events and emits 'anomaly_detected' events
    if simple heuristic thresholds are exceeded.
    """
    def __init__(self, name="monitor"):
        self.name = name
        self.running = False

    async def run(self):
        self.running = True
        while True:
            evt = await EVENT_QUEUE.get()
            try:
                if evt.get("type") != "telem_ingest":
                    # put it back for others if not interested
                    EVENT_QUEUE.put_nowait(evt)
                    await asyncio.sleep(0.01)
                    continue

                # Example heuristic anomaly detection (tweak as needed)
                data = evt["payload"]
                anomalies = []
                if data.get("Surface_Temperature", 0) > 120:
                    anomalies.append("HighSurfaceTemp")
                if data.get("Vibration_Amplitude", 0) > 8.0:
                    anomalies.append("HighVibration")
                if data.get("Exhaust_Temperature", 0) > 550:
                    anomalies.append("HighExhaustTemp")

                if anomalies:
                    # emit anomaly event for downstream agents
                    await EVENT_QUEUE.put({
                        "type": "anomaly_detected",
                        "payload": {
                            "vehicle_id": data.get("vehicle_id"),
                            "telem_id": evt.get("telem_id"),
                            "features": data,
                            "anomalies": anomalies,
                            "timestamp": evt.get("timestamp")
                        }
                    })
            except Exception as e:
                print("MonitoringAgent error:", e)
            finally:
                # small sleep to avoid tight loop in case of re-queued events
                await asyncio.sleep(0.01)
