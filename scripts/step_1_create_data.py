import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eval_pipeline.config import load_config
from eval_pipeline.create_data import CreateDataConfig, run_create_data


def main() -> None:
    parser = argparse.ArgumentParser(description="Create QA evaluation dataset from PDFs")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    create_cfg = cfg["create_data"]
    model_cfg = cfg["model"]
    openai_cfg = model_cfg.get("openai", {})

    api_key = openai_cfg.get("api_key") or os.getenv(openai_cfg.get("api_key_env", "OPENAI_API_KEY"), "")

    payload = CreateDataConfig(
        book_type=create_cfg.get("book_type", "dataset"),
        pdf_folder=create_cfg.get("pdf_folder", ""),
        output_folder=create_cfg.get("output_folder", "./output/create_data"),
        model_name=create_cfg.get("model_name", "gpt-4o-mini"),
        number_questions=int(create_cfg.get("number_questions", 5)),
        dup_threshold=float(create_cfg.get("dup_threshold", 0.9)),
        max_chars_per_pdf=int(create_cfg.get("max_chars_per_pdf", 6000)),
        openai_api_key=api_key,
    )

    run_create_data(payload)


if __name__ == "__main__":
    main()