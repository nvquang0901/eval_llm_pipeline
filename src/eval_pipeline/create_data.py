from __future__ import annotations

import os
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

from openai import OpenAI
from PyPDF2 import PdfReader
from tqdm import tqdm

from eval_pipeline.io_utils import parse_json_payload, save_json


PROMPT_TEMPLATE = """
You are an education content extractor and dataset builder.

Task:
- Read the provided PDF text.
- Generate exactly {number_questions} question-answer pairs suitable for grade {class_name}.
- Keep language simple, concise, and factual.
- Return JSON list only.

Output format:
[
  {{"id": 1, "test_data": "...", "expected_result": "..."}}
]
"""


@dataclass
class CreateDataConfig:
    book_type: str
    pdf_folder: str
    output_folder: str
    model_name: str
    number_questions: int = 5
    dup_threshold: float = 0.9
    max_chars_per_pdf: int = 6000
    openai_api_key: str = ""


def _normalize(text: str) -> str:
    text = re.sub(r"[^\w\s]", "", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def _similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, _normalize(a), _normalize(b)).ratio()


def extract_text_from_pdf(path: str, max_chars: int) -> str:
    text = ""
    try:
        reader = PdfReader(path)
        for page in reader.pages:
            text += page.extract_text() or ""
            if len(text) > max_chars:
                break
    except Exception as exc:
        print(f"Cannot read {path}: {exc}")
    return text[:max_chars]


def _generate_for_pdf(client: OpenAI, cfg: CreateDataConfig, pdf_path: str, class_name: str) -> list[dict]:
    content = extract_text_from_pdf(pdf_path, cfg.max_chars_per_pdf)
    if not content.strip():
        return []

    prompt = PROMPT_TEMPLATE.format(number_questions=cfg.number_questions, class_name=class_name)
    try:
        resp = client.chat.completions.create(
            model=cfg.model_name,
            messages=[
                {"role": "system", "content": "You create high-quality Vietnamese school QA datasets."},
                {"role": "user", "content": prompt + "\n\n" + content},
            ],
            temperature=0.3,
            max_tokens=2500,
        )
        raw = resp.choices[0].message.content.strip()
        payload = parse_json_payload(raw)
        if isinstance(payload, list):
            return payload
        if isinstance(payload, dict):
            if "data" in payload and isinstance(payload["data"], list):
                return payload["data"]
            if "items" in payload and isinstance(payload["items"], list):
                return payload["items"]
        return []
    except Exception as exc:
        print(f"Generate failed for {class_name}: {exc}")
        return []


def _flatten_class_group(class_group: dict[str, list[dict]], key_name: str) -> dict:
    merged = []
    idx = 1
    for _, items in class_group.items():
        for item in items:
            merged.append(
                {
                    "id": idx,
                    "test_data": str(item.get("test_data", "")).strip(),
                    "expected_result": str(item.get("expected_result", "")).strip(),
                }
            )
            idx += 1
    return {key_name: merged}


def _dedup(items: list[dict], threshold: float) -> list[dict]:
    filtered: list[dict] = []
    for item in items:
        is_dup = any(
            _similarity(item.get("test_data", ""), old.get("test_data", "")) > threshold
            or _similarity(item.get("expected_result", ""), old.get("expected_result", "")) > threshold
            for old in filtered
        )
        if not is_dup:
            filtered.append(item)

    for i, item in enumerate(filtered, start=1):
        item["id"] = i
    return filtered


def run_create_data(cfg: CreateDataConfig) -> dict:
    if not cfg.openai_api_key:
        raise ValueError("openai_api_key is required for create_data step")

    os.makedirs(cfg.output_folder, exist_ok=True)
    pdfs = sorted([f for f in os.listdir(cfg.pdf_folder) if f.lower().endswith(".pdf")])

    client = OpenAI(api_key=cfg.openai_api_key)

    class_group: dict[str, list[dict]] = {}
    for filename in tqdm(pdfs, desc=f"create_data:{cfg.book_type}"):
        class_name = Path(filename).stem.replace(" ", "_").lower()
        pdf_path = os.path.join(cfg.pdf_folder, filename)
        rows = _generate_for_pdf(client, cfg, pdf_path, class_name)
        for i, row in enumerate(rows, start=1):
            row["id"] = i
        class_group[class_name] = rows
        save_json(os.path.join(cfg.output_folder, f"{class_name}.json"), rows)

    merged_path = os.path.join(cfg.output_folder, "dataset_eval_all_classes.json")
    save_json(merged_path, {"class_group": class_group})

    flat = _flatten_class_group(class_group, cfg.book_type)
    flat_path = os.path.join(cfg.output_folder, f"data_eval_{cfg.book_type}_raw.json")
    save_json(flat_path, flat)

    filtered_items = _dedup(flat[cfg.book_type], cfg.dup_threshold)
    final_data = {cfg.book_type: filtered_items}
    final_path = os.path.join(cfg.output_folder, f"data_eval_{cfg.book_type}.json")
    save_json(final_path, final_data)
    print(f"create_data done: {len(filtered_items)} records -> {final_path}")

    return final_data
