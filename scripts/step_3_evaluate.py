import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eval_pipeline.config import load_config
from eval_pipeline.evaluate import EvalConfig, run_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate inference results")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    payload = EvalConfig(model_cfg=cfg["model"], eval_cfg=cfg["eval"])
    run_evaluation(payload)


if __name__ == "__main__":
    main()