"""Native Apple Silicon MLX backend plan and command builders.

Inspired by akaiHuang/mlx-heretic (Apache-2.0) and nateGeorge/mlx-abliterate (MIT).
"""

from __future__ import annotations

import os
from pathlib import Path

MLX_HERETIC_REPO = "git+https://github.com/akaiHuang/mlx-heretic.git"
MLX_PACKAGES = ["mlx-lm", MLX_HERETIC_REPO]

UNIFIED_BUDGET_SHARE = 0.75
MLX_FULL_FACTOR, MLX_FULL_FIXED = 2.1, 1.5
MLX_Q4_FACTOR, MLX_Q4_FIXED = 0.65, 1.5


def _bin(venv: Path | str, name: str) -> Path:
    v = Path(venv)
    return v / ("Scripts" if os.name == "nt" else "bin") / (name + (".exe" if os.name == "nt" else ""))


def is_apple_silicon(hw: dict) -> bool:
    """True when hw describes an Apple Silicon machine with unified memory."""
    if not isinstance(hw, dict):
        return False
    if hw.get("mode") == "unified":
        return True
    return hw.get("os") == "macos" and str(hw.get("arch") or "").lower() in ("arm64", "aarch64")


def need_mlx_full_gb(params_b: float) -> float:
    return round(float(params_b) * MLX_FULL_FACTOR + MLX_FULL_FIXED, 1)


def need_mlx_4bit_gb(params_b: float) -> float:
    return round(float(params_b) * MLX_Q4_FACTOR + MLX_Q4_FIXED, 1)


def mlx_plan(params_b: float, hw: dict) -> dict:
    """Hardware plan for Apple Silicon unified memory using MLX."""
    ram = float(hw.get("ram_gb") or 0)
    budget = round(ram * UNIFIED_BUDGET_SHARE, 1)
    need_full = need_mlx_full_gb(params_b)
    need_4bit = need_mlx_4bit_gb(params_b)
    plan = {
        "mode": "cannot",
        "backend": "mlx",
        "params_b": params_b,
        "vram_gb": ram,
        "ram_gb": ram,
        "budget_gb": budget,
        "need_full_gb": need_full,
        "need_4bit_gb": need_4bit,
        "need_ram_4bit_gb": need_4bit,
        "reason": "",
    }
    if ram <= 0:
        plan["reason"] = "could not detect unified memory size on this Mac"
    elif budget >= need_full:
        plan["mode"] = "mlx_full"
    elif budget >= need_4bit:
        plan["mode"] = "mlx_4bit"
    else:
        plan["reason"] = (
            "needs about %.0f GB of unified memory (4-bit MLX) and this Mac has %.0f GB usable (%.0f GB total)"
            % (need_4bit, budget, ram)
        )
    return plan


def mlx_venv_steps(py: list[str], venv: Path | str) -> list[tuple[str, list[str]]]:
    """[(label, argv)] that create an MLX venv with mlx-lm and mlx-heretic (no PyTorch CUDA)."""
    pip = [str(_bin(venv, "python")), "-m", "pip", "install"]
    return [
        ("Creating the MLX environment", list(py) + ["-m", "venv", str(venv)]),
        ("Updating pip", pip + ["--upgrade", "pip"]),
        ("Installing MLX and mlx-heretic", pip + list(MLX_PACKAGES)),
    ]


def mlx_command(
    venv: Path | str,
    model: str,
    save_dir: Path | str,
    trials: int,
    quant_4bit: bool = False,
) -> list[str]:
    """Build the mlx-heretic CLI command."""
    cmd = [
        str(_bin(venv, "mlx-heretic")),
        "--model",
        str(model),
        "--save-directory",
        str(save_dir),
        "--n-trials",
        str(int(trials)),
    ]
    if quant_4bit:
        cmd += ["--quantize", "4bit"]
    return cmd
