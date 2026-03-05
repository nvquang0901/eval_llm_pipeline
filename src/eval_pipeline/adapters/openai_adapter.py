from __future__ import annotations

import os

from openai import OpenAI

from eval_pipeline.io_utils import parse_json_object


class OpenAIAdapter:
    def __init__(self, model_name: str, temperature: float = 0.3, api_key: str | None = None, api_key_env: str = "OPENAI_API_KEY"):
        key = api_key or os.getenv(api_key_env)
        if not key:
            raise ValueError(f"Missing OpenAI API key. Set {api_key_env} or provide api_key in config.")
        self.client = OpenAI(api_key=key)
        self.model = model_name
        self.temperature = temperature

    def generate(self, prompt: str) -> str:
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a concise and accurate teacher assistant."},
                    {"role": "user", "content": prompt},
                ],
                temperature=self.temperature,
                max_tokens=500,
            )
            result = response.choices[0].message.content.strip()
            maybe_json = parse_json_object(result)
            return str(maybe_json.get("answer", result))
        except Exception as exc:
            print(f"OpenAIAdapter error: {exc}")
            return "[API_ERROR]"