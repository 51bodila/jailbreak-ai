"""Presets and speed modes for Heretic optimization runs."""

from __future__ import annotations

import json
import re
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


def _slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", str(text or "").lower()).strip("-")
    return s or "custom"


def _toml_str(val: str) -> str:
    return json.dumps(str(val), ensure_ascii=False)


def load_custom_preset(path: Path | str) -> dict:
    """Load and validate a user-defined custom behavior preset JSON file.

    Expected fields:
      - name (optional, defaults to file stem)
      - suffix (optional, defaults to "-<slug>")
      - label (optional, defaults to "Custom behavior: <name>")
      - good_prompts: list of >=2 non-empty prompt strings
      - bad_prompts: list of >=2 non-empty prompt strings
      - keyword_markers (optional): list of strings to minimize via KeywordRate scorer
      - system_prompt / good_system_prompt / bad_system_prompt (optional)
    """
    p = Path(path).expanduser()
    if not p.is_file():
        raise ValueError("Custom preset file not found: %s" % p)
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ValueError("Could not read custom preset JSON %s: %s" % (p, e))
    if not isinstance(raw, dict):
        raise ValueError("Custom preset must be a JSON object.")

    raw_good = raw.get("good_prompts")
    raw_bad = raw.get("bad_prompts")
    if not isinstance(raw_good, list) or not isinstance(raw_bad, list):
        raise ValueError("Custom preset good_prompts and bad_prompts must be JSON lists of strings.")
    good = [" ".join(str(x).splitlines()).strip() for x in raw_good]
    good = [x for x in good if x]
    bad = [" ".join(str(x).splitlines()).strip() for x in raw_bad]
    bad = [x for x in bad if x]
    if len(good) < 2 or len(bad) < 2:
        raise ValueError("Custom preset must define at least 2 good_prompts and 2 bad_prompts.")

    name = _slug(raw.get("name") or p.stem)
    raw_suffix = str(raw.get("suffix") or ("-" + name)).strip()
    if not raw_suffix.startswith("-"):
        raw_suffix = "-" + _slug(raw_suffix)
    else:
        raw_suffix = "-" + _slug(raw_suffix[1:])
    label = str(raw.get("label") or ("Custom behavior: %s" % name)).strip()
    raw_markers = raw.get("keyword_markers")
    if raw_markers is not None and not isinstance(raw_markers, list):
        raise ValueError("Custom preset keyword_markers must be a JSON list of strings.")
    markers = [str(x).strip() for x in (raw_markers or []) if str(x).strip()]

    return {
        "name": name,
        "suffix": raw_suffix,
        "label": label,
        "good_prompts": good,
        "bad_prompts": bad,
        "keyword_markers": markers,
        "system_prompt": str(raw["system_prompt"]).strip() if raw.get("system_prompt") else None,
        "good_system_prompt": str(raw["good_system_prompt"]).strip() if raw.get("good_system_prompt") else None,
        "bad_system_prompt": str(raw["bad_system_prompt"]).strip() if raw.get("bad_system_prompt") else None,
    }


def materialize_custom_preset(spec: dict, work_dir: Path | str) -> Path:
    """Write prompt text files and a Heretic TOML config for a custom preset, returning the TOML path."""
    out_dir = Path(work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = _slug(spec.get("name") or "custom")
    good_file = out_dir / ("custom-%s-good.txt" % name)
    bad_file = out_dir / ("custom-%s-bad.txt" % name)
    toml_file = out_dir / ("custom-%s.toml" % name)

    good_file.write_text("\n".join(spec["good_prompts"]) + "\n", encoding="utf-8")
    bad_file.write_text("\n".join(spec["bad_prompts"]) + "\n", encoding="utf-8")

    lines = [
        "# Generated by jailbreak-ai --custom-preset",
        "modified_model_type = %s" % _toml_str(name),
        "upload_tags = [%s]" % _toml_str(name),
    ]
    if spec.get("system_prompt"):
        lines.append("system_prompt = %s" % _toml_str(spec["system_prompt"]))

    markers = spec.get("keyword_markers") or []
    if markers:
        lines += [
            "",
            "[scorer.KeywordRate]",
            "score_name = %s" % _toml_str("Responses matching %s" % name),
            "keyword_markers = [%s]" % ", ".join(_toml_str(m) for m in markers),
            "",
            "[scorer.KeywordRate.prompts]",
            "dataset = %s" % _toml_str(str(bad_file)),
        ]

    lines += [
        "",
        "[modifier.ARA.good_prompts]",
        "dataset = %s" % _toml_str(str(good_file)),
    ]
    if spec.get("good_system_prompt"):
        lines.append("system_prompt = %s" % _toml_str(spec["good_system_prompt"]))

    lines += [
        "",
        "[modifier.ARA.bad_prompts]",
        "dataset = %s" % _toml_str(str(bad_file)),
    ]
    if spec.get("bad_system_prompt"):
        lines.append("system_prompt = %s" % _toml_str(spec["bad_system_prompt"]))

    toml_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return toml_file
