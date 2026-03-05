from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    cfg.setdefault("model", {})
    cfg.setdefault("create_data", {})
    cfg.setdefault("data", {})
    cfg.setdefault("prompt", {})
    cfg.setdefault("eval", {})

    cfg["model"].setdefault("openai", {})
    cfg["model"].setdefault("ollama", {})
    cfg["model"].setdefault("hf", {})

    return cfg