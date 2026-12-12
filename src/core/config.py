"""YAML configuration loading with explicit defaults.

All tunables (arm geometry, safety thresholds, filter bands) live in configs/*.yaml
so that hardware changes never require code changes.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"
MODELS_DIR = PROJECT_ROOT / "models"
DATASETS_DIR = PROJECT_ROOT / "datasets"


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_yaml(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_absolute() and not p.exists():
        p = CONFIG_DIR / p
    with open(p, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"config {p} must be a mapping")
    return data


def load_config(name: str = "system.yaml", overrides: dict | None = None) -> dict[str, Any]:
    """Load configs/system.yaml (which may `include:` other files) and apply overrides."""
    cfg = load_yaml(name)
    for inc in cfg.pop("include", []) or []:
        cfg = deep_merge(load_yaml(inc), cfg)
    return deep_merge(cfg, overrides or {})
