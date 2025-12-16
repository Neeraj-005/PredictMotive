# agents/bus.py
import asyncio
from typing import Dict, Any

# single global queue used by agents (replace with Redis pub/sub for scale)
EVENT_QUEUE: "asyncio.Queue[Dict[str, Any]]" = asyncio.Queue()
