"""Utilities: config loading, checkpointing, and helpers."""

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config file."""
    with open(path) as f:
        return yaml.safe_load(f)


def load_all_configs(config_dir: str | Path = "configs") -> dict[str, Any]:
    """Load all config files from the config directory into a single dict."""
    config_dir = Path(config_dir)
    configs = {}
    for name in ["train", "env", "domain_rand", "reward", "eval", "viz"]:
        path = config_dir / f"{name}.yaml"
        if path.exists():
            configs[name] = load_config(path)
    return configs


def merge_config_overrides(
    base: dict[str, Any], overrides: dict[str, Any]
) -> dict[str, Any]:
    """Merge flat dot-notation overrides into a nested config dict.

    Example: {"ppo.learning_rate": 1e-3} updates base["ppo"]["learning_rate"].
    """
    result = _deep_copy_dict(base)
    for key, value in overrides.items():
        parts = key.split(".")
        d = result
        for part in parts[:-1]:
            d = d.setdefault(part, {})
        d[parts[-1]] = value
    return result


def _deep_copy_dict(d: dict) -> dict:
    """Deep copy a nested dict (avoids importing copy)."""
    result = {}
    for k, v in d.items():
        if isinstance(v, dict):
            result[k] = _deep_copy_dict(v)
        elif isinstance(v, list):
            result[k] = list(v)
        else:
            result[k] = v
    return result


def flatten_config(d: dict, prefix: str = "") -> dict[str, Any]:
    """Flatten a nested dict to dot-notation keys for WandB logging."""
    items = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            items.update(flatten_config(v, key))
        else:
            items[key] = v
    return items
