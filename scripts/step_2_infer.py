import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eval_pipeline.config import load_config
from eval_pipeline.infer import InferConfig, run_inference


def main() -> None:
    parser = argparse.ArgumentParser(description="Run model inference for evaluation dataset")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    payload = InferConfig(
        model_cfg=cfg["model"],
        data_cfg=cfg["data"],
        prompt_template=cfg["prompt"].get("template", "{question}"),
    )
    run_inference(payload)


if __name__ == "__main__":
    main()