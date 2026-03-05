from __future__ import annotations

from huggingface_hub import InferenceClient

from eval_pipeline.io_utils import parse_json_object


class HFAdapter:
    def __init__(self, model_id: str, token: str | None = None, temperature: float = 0.3):
        self.client = InferenceClient(model=model_id, token=token)
        self.temperature = temperature

    def generate(self, prompt: str) -> str:
        try:
            response = self.client.chat_completion(
                model=self.client.model,
                messages=[
                    {"role": "system", "content": "You are a concise and accurate teacher assistant."},
                    {"role": "user", "content": prompt},
                ],
                temperature=self.temperature,
                max_tokens=500,
            )
            content = response.choices[0].message.content.strip()
            maybe_json = parse_json_object(content)
            return str(maybe_json.get("answer", content))
        except Exception as exc:
            print(f"HFAdapter error: {exc}")
            return "[HF_ERROR]"