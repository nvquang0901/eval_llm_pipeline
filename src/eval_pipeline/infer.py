from __future__ import annotations

import os
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from eval_pipeline.adapters import HFAdapter, OllamaAdapter, OpenAIAdapter
from eval_pipeline.io_utils import load_json, save_json


@dataclass
class InferConfig:
    model_cfg: dict
    data_cfg: dict
    prompt_template: str


def _build_adapter(model_cfg: dict):
    model_type = model_cfg.get("type", "openai")
    temp = float(model_cfg.get("temperature", 0.3))

    if model_type == "openai":
        openai_cfg = model_cfg.get("openai", {})
        return OpenAIAdapter(
            model_name=model_cfg.get("name", "gpt-4o-mini"),
            temperature=temp,
            api_key=openai_cfg.get("api_key", ""),
            api_key_env=openai_cfg.get("api_key_env", "OPENAI_API_KEY"),
        )

    if model_type == "ollama":
        ollama_cfg = model_cfg.get("ollama", {})
        return OllamaAdapter(
            model_name=ollama_cfg.get("model", model_cfg.get("name", "")),
            base_url=ollama_cfg.get("base_url", "http://localhost:11434"),
            temperature=temp,
        )

    if model_type == "hf":
        hf_cfg = model_cfg.get("hf", {})
        return HFAdapter(
            model_id=hf_cfg.get("model_id", ""),
            token=hf_cfg.get("token", ""),
            temperature=temp,
        )

    raise ValueError(f"Unsupported model type: {model_type}")


def _flatten_dataset(data: Any) -> list[dict]:
    merged: list[dict] = []

    if isinstance(data, dict) and "dataset" in data and isinstance(data["dataset"], list):
        for item in data["dataset"]:
            row = dict(item)
            row.setdefault("subject", "dataset")
            merged.append(row)
        return merged

    if isinstance(data, dict):
        for key, items in data.items():
            if isinstance(items, list):
                for item in items:
                    row = dict(item)
                    row.setdefault("subject", key)
                    merged.append(row)
            elif isinstance(items, dict):
                for sub_key, sub_items in items.items():
                    if not isinstance(sub_items, list):
                        continue
                    for item in sub_items:
                        row = dict(item)
                        row.setdefault("subject", f"{key}/{sub_key}")
                        merged.append(row)
        return merged

    if isinstance(data, list):
        for item in data:
            row = dict(item)
            row.setdefault("subject", "dataset")
            merged.append(row)
        return merged

    raise ValueError("Unsupported input dataset format")


def run_inference(cfg: InferConfig) -> str:
    adapter = _build_adapter(cfg.model_cfg)

    data_input = cfg.data_cfg.get("input")
    if not data_input:
        raise ValueError("data.input is required")

    output_dir = cfg.data_cfg.get("output", "./output/inference")
    sleep_sec = float(cfg.data_cfg.get("sleep", 0.5))

    records = _flatten_dataset(load_json(data_input))
    print(f"inference samples: {len(records)}")

    start = datetime.now()
    total_gen_time = 0.0

    for idx, item in enumerate(records, start=1):
        question = str(item.get("test_data", ""))
        prompt = cfg.prompt_template.format(question=question)

        if idx % 10 == 0 or idx == 1 or idx == len(records):
            print(f"[{idx}/{len(records)}] {question[:80]}")

        t0 = time.time()
        response = adapter.generate(prompt)
        gen_time = round(time.time() - t0, 3)

        item["response_result"] = response
        item["generation_time_sec"] = gen_time
        total_gen_time += gen_time

        if sleep_sec > 0:
            time.sleep(sleep_sec)

    end = datetime.now()
    total_duration = (end - start).total_seconds()
    avg_time = total_gen_time / len(records) if records else 0.0

    grouped: dict[str, list[dict]] = {}
    for item in records:
        subject = item.get("subject", "unknown")
        grouped.setdefault(subject, []).append(
            {
                "id": item.get("id"),
                "test_data": item.get("test_data", ""),
                "expected_result": item.get("expected_result", ""),
                "response_result": item.get("response_result", ""),
                "generation_time_sec": item.get("generation_time_sec", 0),
            }
        )

    model_type = cfg.model_cfg.get("type", "unknown")
    model_name = cfg.model_cfg.get("name") or cfg.model_cfg.get("ollama", {}).get("model", "unknown")

    output_data = {
        "metadata": {
            "model_type": model_type,
            "model_name": model_name,
            "num_samples": len(records),
            "processing_time_sec": round(total_duration, 2),
            "total_generation_time_sec": round(total_gen_time, 2),
            "avg_generation_time_sec": round(avg_time, 3),
            "start_time": start.strftime("%Y-%m-%d %H:%M:%S"),
            "end_time": end.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "results": grouped,
    }

    filename = f"data_eval_response_{model_type}_{str(model_name).replace('/', '_')}.json"
    result_path = os.path.join(output_dir, filename)
    save_json(result_path, output_data)

    print(f"inference done -> {result_path}")
    return result_path