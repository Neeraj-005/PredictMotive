# agents/llm.py
import requests
import os
from typing import Optional

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")  # change if needed
MODEL_NAME = os.getenv("OLLAMA_MODEL", "phi-3.5")  # example

def llm_generate(prompt: str, max_tokens: int = 256) -> str:
    """
    Try Ollama HTTP API; if not reachable, return a simple deterministic reply.
    """
    try:
        url = f"{OLLAMA_URL}/api/generate"
        payload = {"model": MODEL_NAME, "prompt": prompt, "max_tokens": max_tokens}
        r = requests.post(url, json=payload, timeout=5)
        r.raise_for_status()
        data = r.json()
        # Ollama response structure may vary; try to extract text content robustly
        if isinstance(data, dict) and "results" in data and data["results"]:
            return "".join([res.get("content", "") for res in data["results"]])
        if "text" in data:
            return data["text"]
        return str(data)
    except Exception:
        # fallback: simple template echo
        return "LLM unavailable — explanation: " + (prompt[:300] + "...") 
