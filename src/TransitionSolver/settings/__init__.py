"""Resolve PhaseTracer settings shared by command-line examples and ``ts``."""

import json
from pathlib import Path


def deep_merge(a: dict, b: dict) -> dict:
    """Return a merged dict where b overwrites a recursively."""
    out = dict(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_json(path: str | Path) -> dict:
    if Path(path).exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def load_point_settings(point_settings_file, point_file_name: str) -> dict:
    """Default to the point file name with a .pt.json suffix."""
    if point_settings_file is None:
        point_settings_file = Path(point_file_name).with_suffix(".pt.json")
    return load_json(point_settings_file)


def load_model_settings(model_settings_file, model: str) -> dict:
    """Default to the package's PT_settings_<MODEL>.json file."""
    if model_settings_file is None:
        model_settings_file = (
            Path(__file__).resolve().parent / f"PT_settings_{model}.json"
        )
    return load_json(model_settings_file)


def create_pt_settings(
    model_settings_file, point_settings_file, model, point_file_name, *other_files
):
    """Merge model settings, point settings, then extra files in order."""
    model_settings = load_model_settings(model_settings_file, model)
    point_settings = load_point_settings(point_settings_file, point_file_name)
    other_settings = [load_json(name) for name in other_files]

    pt_settings = model_settings.copy()
    for settings in [point_settings, *other_settings]:
        pt_settings = deep_merge(pt_settings, settings)
    return pt_settings
