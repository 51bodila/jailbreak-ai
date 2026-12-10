"""Presets and speed modes for Heretic optimization runs."""

from __future__ import annotations

from pathlib import Path

PRESETS = {
    "uncensor": {
        "config": None,
        "suffix": "-jb",
        "label": "Remove refusals",
    },
    "no-slop": {
        "config": "config.noslop.toml",
        "suffix": "-noslop",
        "label": "Remove AI slop and clichés",
    },
    "no-syco": {
        "config": "config.nosyco.toml",
        "suffix": "-nosyco",
        "label": "Remove sycophancy",
    },
    "terse": {
        "config": "config.terse.toml",
        "suffix": "-terse",
        "label": "Make answers concise and direct",
    },
    "no-humor": {
        "config": "config.nohumor.toml",
        "suffix": "-nohumor",
        "label": "Remove forced humor",
    },
}

SPEED_MODES = {
    "fast": {
        "trials": 15,
        "early_stop": True,
        "label": "Fast (15 trials, early stop)",
    },
    "balanced": {
        "trials": 50,
        "early_stop": True,
        "label": "Balanced (50 trials, early stop)",
    },
    "deep": {
        "trials": 100,
        "early_stop": False,
        "label": "Deep (100 trials, full search)",
    },
}


def get_preset(name: str) -> dict:
    """Return the preset metadata dict, or raise ValueError for unknown names."""
    key = (name or "uncensor").strip().lower()
    if key not in PRESETS:
        valid = ", ".join(PRESETS)
        raise ValueError("Unknown preset %r (choose from: %s)" % (name, valid))
    return dict(PRESETS[key])


def preset_config_path(name: str, fork_dir: Path | str) -> Path | None:
    """Return the path to the vendored Heretic TOML config for this preset, or None for default."""
    cfg = get_preset(name)["config"]
    if not cfg:
        return None
    return Path(fork_dir) / cfg


def preset_suffix(name: str) -> str:
    """Return the Ollama model name suffix for this preset."""
    return get_preset(name)["suffix"]
