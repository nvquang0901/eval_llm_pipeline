from __future__ import annotations

import requests

from eval_pipeline.io_utils import parse_json_object


class OllamaAdapter:
    def __init__(self, model_name: str, base_url: str = "http://localhost:11434", temperature: float = 0.3):
        self.model = model_name
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature

    def generate(self, prompt: str) -> str:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": self.temperature},
        }

        try:
            resp = requests.post(f"{self.base_url}/api/generate", json=payload, timeout=180)
            resp.raise_for_status()
            output = resp.json().get("response", "").strip()
            maybe_json = parse_json_object(output)
            return str(maybe_json.get("answer", output))
        except Exception as exc:
            print(f"OllamaAdapter error: {exc}")
            return "[OLLAMA_ERROR]"