from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

import evaluate as hf_evaluate
import numpy as np
from openai import OpenAI
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm

from eval_pipeline.io_utils import load_json, parse_json_object, save_json


@dataclass
class EvalConfig:
    model_cfg: dict
    eval_cfg: dict


def _extract_items(data_json: Any) -> list[dict]:
    if isinstance(data_json, dict):
        if "results" in data_json and isinstance(data_json["results"], dict):
            merged = []
            for subject, items in data_json["results"].items():
                if not isinstance(items, list):
                    continue
                for item in items:
                    row = dict(item)
                    row.setdefault("subject", subject)
                    merged.append(row)
            return merged

        if "dataset" in data_json and isinstance(data_json["dataset"], list):
            return list(data_json["dataset"])

    if isinstance(data_json, list):
        return list(data_json)

    raise ValueError("Cannot locate evaluation items in input JSON")


def _build_llm_client(model_cfg: dict) -> tuple[OpenAI, str]:
    openai_cfg = model_cfg.get("openai", {})
    api_key = openai_cfg.get("api_key")
    if not api_key:
        import os

        api_key = os.getenv(openai_cfg.get("api_key_env", "OPENAI_API_KEY"), "")

    if not api_key:
        raise ValueError("OpenAI API key is required for llm_grader")

    return OpenAI(api_key=api_key), model_cfg.get("name", "gpt-4o-mini")


def run_evaluation(cfg: EvalConfig) -> str:
    data_path = cfg.eval_cfg.get("input_eval")
    out_path = cfg.eval_cfg.get("output_eval")
    llm_grader_model = cfg.eval_cfg.get("llm_grader", "gpt-4o-mini")
    cosine_model_name = cfg.eval_cfg.get("cosine_model", "sentence-transformers/all-MiniLM-L6-v2")
    bert_model_name = cfg.eval_cfg.get("bertscore_model", "bert-base-multilingual-cased")

    if not data_path or not out_path:
        raise ValueError("eval.input_eval and eval.output_eval are required")

    raw = load_json(data_path)
    items = _extract_items(raw)

    client, _ = _build_llm_client(cfg.model_cfg)
    embedder = SentenceTransformer(cosine_model_name)

    bleu_metric = hf_evaluate.load("bleu")
    rouge_metric = hf_evaluate.load("rouge")
    bert_metric = hf_evaluate.load("bertscore")

    def cosine_sim(a: str, b: str) -> float:
        emb = embedder.encode([a, b])
        return float(cosine_similarity([emb[0]], [emb[1]])[0][0])

    def llm_grader(question: str, gold: str, pred: str) -> dict:
        prompt = f"""
You are a teacher grader.
Score student answer from 0 to 1.
Return strict JSON: {{"score": 0.0, "comment": "short comment"}}

Question: {question}
Expected: {gold}
Student: {pred}
"""
        try:
            resp = client.chat.completions.create(
                model=llm_grader_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
            )
            text = resp.choices[0].message.content.strip()
            parsed = parse_json_object(text)
            score = float(parsed.get("score", 0)) if parsed else 0.0
            comment = str(parsed.get("comment", "unparsed")) if parsed else "unparsed"
            if np.isnan(score):
                score = 0.0
            return {"score": max(0.0, min(1.0, score)), "comment": comment}
        except Exception as exc:
            return {"score": 0.0, "comment": f"llm_error: {exc}"}

    results = []
    metrics_all = {"bleu": [], "rouge": [], "cosine": [], "bert": [], "llm": []}

    for item in tqdm(items, desc="evaluating"):
        q = str(item.get("test_data", ""))
        gold = str(item.get("expected_result", ""))
        pred = str(item.get("response_result", ""))
        if not q or not gold or not pred:
            continue

        bleu = bleu_metric.compute(predictions=[pred], references=[[gold]])["bleu"]
        rouge_l = rouge_metric.compute(predictions=[pred], references=[gold])["rougeL"]
        cos = cosine_sim(pred, gold)
        bert = float(bert_metric.compute(predictions=[pred], references=[gold], model_type=bert_model_name)["f1"][0])
        llm = llm_grader(q, gold, pred)

        results.append(
            {
                "id": item.get("id"),
                "question": q,
                "expected_result": gold,
                "response_result": pred,
                "generation_time_sec": item.get("generation_time_sec"),
                "metrics": {
                    "BLEU": bleu,
                    "ROUGE-L": rouge_l,
                    "Cosine": cos,
                    "BERTScore": bert,
                    "LLM_Score": llm["score"],
                },
                "llm_comment": llm["comment"],
            }
        )

        metrics_all["bleu"].append(bleu)
        metrics_all["rouge"].append(rouge_l)
        metrics_all["cosine"].append(cos)
        metrics_all["bert"].append(bert)
        metrics_all["llm"].append(llm["score"])

    summary = {
        "avg_BLEU": float(np.mean(metrics_all["bleu"])) if metrics_all["bleu"] else 0.0,
        "avg_ROUGE-L": float(np.mean(metrics_all["rouge"])) if metrics_all["rouge"] else 0.0,
        "avg_Cosine": float(np.mean(metrics_all["cosine"])) if metrics_all["cosine"] else 0.0,
        "avg_BERTScore": float(np.mean(metrics_all["bert"])) if metrics_all["bert"] else 0.0,
        "avg_LLM": float(np.mean(metrics_all["llm"])) if metrics_all["llm"] else 0.0,
    }

    output = {
        "metadata": raw.get("metadata", {}) if isinstance(raw, dict) else {},
        "summary": summary,
        "results": results,
    }
    save_json(out_path, output)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return out_path