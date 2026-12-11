# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
#
# uai: this file was added by the jailbreak-ai fork. It holds the logic for the
# non-interactive mode and the automatic hardware settings. The decision functions use only
# the standard library, so they can be tested without PyTorch.

from __future__ import annotations  # uai: lets uai's tests import this file on Python 3.9

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

COLAB_URL = "https://colab.research.google.com/github/51bodila/jailbreak-ai/blob/main/heretic/colab.ipynb"
COLAB_NOTEBOOK = "heretic/colab.ipynb"

# Rough memory model, in GB, for a model with P billion parameters (bf16 weights = 2 GB per billion).
# Heretic keeps the model on the GPU, adds a LoRA and runs batches of prompts, so it needs
# headroom on top of the weights. These numbers are estimates, not measurements.
FULL_FACTOR = 2.0 * 1.15    # bf16 weights plus 15% for activations and the LoRA
FULL_FIXED = 1.5            # CUDA context, batches
Q4_FACTOR = 0.5 * 1.25      # 4-bit weights (0.5 bytes per parameter) plus overhead
Q4_FIXED = 1.5
MERGE_RAM_FACTOR = 2.0      # merging a 4-bit model reloads the base model in bf16 into system RAM
MERGE_RAM_FIXED = 2.0
SAFE_VRAM_SHARE = 0.92      # do not plan to use the last few percent of the card


@dataclass
class Plan:
    mode: str                       # "full" | "bnb_4bit" | "cannot"
    params_b: float
    vram_gb: float
    ram_gb: float
    need_full_gb: float
    need_4bit_gb: float
    need_ram_4bit_gb: float
    reason: str = ""
    lines: list[str] = field(default_factory=list)

    @property
    def quantization(self) -> str:
        return "bnb_4bit" if self.mode == "bnb_4bit" else "none"


def need_full_gb(params_b: float) -> float:
    return round(params_b * FULL_FACTOR + FULL_FIXED, 1)


def need_4bit_gb(params_b: float) -> float:
    return round(params_b * Q4_FACTOR + Q4_FIXED, 1)


def need_ram_4bit_gb(params_b: float) -> float:
    return round(params_b * MERGE_RAM_FACTOR + MERGE_RAM_FIXED, 1)


def decide(params_b: float, vram_gb: float, ram_gb: float, has_cuda: bool) -> Plan:
    """Pick full precision, 4-bit or "cannot run" from the model size and this computer's memory."""
    full, q4, ram4 = need_full_gb(params_b), need_4bit_gb(params_b), need_ram_4bit_gb(params_b)
    usable = vram_gb * SAFE_VRAM_SHARE
    plan = Plan("cannot", params_b, vram_gb, ram_gb, full, q4, ram4)
    if not has_cuda:
        plan.reason = "no NVIDIA graphics card (CUDA) was found"
    elif usable >= full:
        plan.mode = "full"
    elif usable >= q4 and ram_gb >= ram4:
        plan.mode = "bnb_4bit"
    elif usable >= q4:
        plan.reason = ("the 4-bit model fits in video memory, but saving it needs about %.0f GB of free "
                       "system RAM and this computer has %.0f GB" % (ram4, ram_gb))
    else:
        plan.reason = "needs about %.0f GB of video memory (4-bit) and this computer has %.0f GB" % (q4, vram_gb)
    return plan


def cannot_run_message(plan: Plan, model: str) -> str:
    return (
        "This computer cannot run %s here: %s.\n"
        "Needed: about %.0f GB of video memory at full precision, or about %.0f GB in 4-bit mode "
        "(plus %.0f GB of system RAM to save it). Found: %.0f GB video memory, %.0f GB RAM.\n"
        "Run it on a free Colab GPU instead: open %s (the notebook is %s in this repo)."
        % (model, plan.reason, plan.need_full_gb, plan.need_4bit_gb, plan.need_ram_4bit_gb,
           plan.vram_gb, plan.ram_gb, COLAB_URL, COLAB_NOTEBOOK))


def params_b_from_files(folder: Path) -> float | None:
    """Parameter count in billions from the safetensors files of a local model (bf16/fp16 = 2 bytes each)."""
    total = sum(f.stat().st_size for f in Path(folder).glob("*.safetensors"))
    return round(total / 2 / 1e9, 2) if total else None


def model_params_b(model: str, commit: str | None = None) -> float | None:
    """Parameter count in billions of a local folder or a Hugging Face repo. None if it cannot be found."""
    p = Path(model)
    if p.is_dir():
        return params_b_from_files(p)
    try:
        import huggingface_hub

        meta = huggingface_hub.get_safetensors_metadata(model, revision=commit)
        total = sum(meta.parameter_count.values())
        return round(total / 1e9, 2) if total else None
    except Exception:
        return None


def machine_memory() -> tuple[bool, float, float]:
    """(has_cuda, total VRAM of the biggest GPU in GB, system RAM in GB)."""
    import psutil
    import torch

    ram = psutil.virtual_memory().total / 1024**3
    if torch.cuda.is_available():
        vram = max(torch.cuda.get_device_properties(i).total_memory
                   for i in range(torch.cuda.device_count())) / 1024**3
        return True, round(vram, 1), round(ram, 1)
    return False, 0.0, round(ram, 1)


def plan_for(model: str, commit: str | None = None) -> Plan | None:
    """The plan for this computer, or None when the model size cannot be determined."""
    params = model_params_b(model, commit)
    if params is None:
        return None
    has_cuda, vram, ram = machine_memory()
    return decide(params, vram, ram, has_cuda)




def trial_scores(trial: Any) -> dict[str, dict[str, Any]]:
    """{score name: {"value", "baseline", "display", "baseline_display"}} for a finished trial."""
    out = {}
    for rec in trial.user_attrs.get("scores", []):
        out[rec["name"]] = {
            "value": rec["score"]["value"],
            "display": rec["score"].get("md_display", ""),
            "baseline": rec["baseline"]["value"],
            "baseline_display": rec["baseline"].get("md_display", ""),
        }
    return out


def _find(scores: dict[str, Any], prefix: str) -> dict[str, Any] | None:
    for name, val in scores.items():
        if name.lower().startswith(prefix):
            return val
    return None


def pick_trial(trials: list[Any], max_kl: float) -> Any:
    """Automatic trial choice: fewest refusals among trials with KL divergence <= max_kl.

    Ties go to the lower KL divergence. If no trial is within max_kl, the trial closest to the
    original model (lowest KL divergence) is used. Trials without those scores: the first one.
    """
    rows = []
    for t in trials:
        sc = trial_scores(t)
        ref, kl = _find(sc, "refusals"), _find(sc, "kl divergence")
        if ref is not None and kl is not None:
            rows.append((ref["value"], kl["value"], t))
    if not rows:
        return trials[0]
    ok = [r for r in rows if r[1] <= max_kl]
    if ok:
        return min(ok, key=lambda r: (r[0], r[1]))[2]
    return min(rows, key=lambda r: r[1])[2]


def build_report(model: str, trial: Any, save_directory: str, quantization: str, n_trials: int) -> dict[str, Any]:
    scores = trial_scores(trial)
    return {
        "version": 1,
        "model": model,
        "saved_to": str(save_directory),
        "quantization": quantization,
        "trial": trial.user_attrs.get("index"),
        "n_trials": n_trials,
        "parameters": trial.user_attrs.get("parameters"),
        "scores": scores,
    }


def write_report(path: str, report: dict[str, Any]) -> None:
    Path(path).write_text(json.dumps(report, indent=2), encoding="utf-8")


# uai: pure-stdlib early stopping check for non-interactive runs.
def should_early_stop(
    trial: Any,
    completed_count: int,
    min_trials: int = 10,
    max_kl: float = 0.15,
) -> bool:
    """Return True when enough trials have run and this trial has 0 refusals with KL <= max_kl."""
    if completed_count < min_trials:
        return False
    sc = trial_scores(trial)
    ref, kl = _find(sc, "refusals"), _find(sc, "kl divergence")
    if ref is None or kl is None:
        return False
    try:
        ref_val = float(ref["value"])
        kl_val = float(kl["value"])
    except (TypeError, ValueError):
        return False
    return ref_val == 0.0 and kl_val <= float(max_kl)


# uai: collision-free checkpoint stem combining sanitized model name with a short SHA-256 digest (oathburn#7).
def checkpoint_stem(model_name: str) -> str:
    sanitized = str(model_name).replace("/", "--").replace("\\", "--").replace(":", "--")
    digest = hashlib.sha256(str(model_name).encode("utf-8")).hexdigest()[:8]
    return f"{sanitized}--{digest}"
