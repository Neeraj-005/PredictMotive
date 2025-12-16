# simple generator to emit synthetic telematics events to ingestion endpoint
import time
import random
import httpx
from datetime import datetime


VEH_ID = "VEH123"
URL = "http://127.0.0.1:8000/ingest"


client = httpx.Client()


for i in range(50):
    payload = {
    "vehicle_id": VEH_ID,
    "timestamp": datetime.utcnow().isoformat(),
    "speed": max(0, random.gauss(60, 15)),
    "rpm": max(500, random.gauss(2500, 800)),
    "coolant_temp": max(20, random.gauss(85, 5)),
    "vibration": abs(random.gauss(0.02, 0.01)),
    "engine_load": random.uniform(10, 90),
    "fuel_level": random.uniform(5, 95),
    "error_codes": None if random.random() > 0.95 else "P0{}".format(random.randint(100,999))
    }
    try:
        r = client.post(URL, json=payload, timeout=5)
        print(i, r.status_code)
    except Exception as e:
        print("err", e)
        time.sleep(0.2)