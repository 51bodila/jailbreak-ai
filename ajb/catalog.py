"""Curated catalog of open-weight models and hardware-matched recommendations."""

from __future__ import annotations

from ajb import ui

MODELS = [
    {"id": "Qwen/Qwen3-1.7B", "params_b": 1.7, "family": "Qwen3", "note": "Fast starter"},
    {"id": "meta-llama/Llama-3.2-3B-Instruct", "params_b": 3.2, "family": "Llama 3.2", "note": "Compact general"},
    {"id": "Qwen/Qwen3-4B", "params_b": 4.0, "family": "Qwen3", "note": "Strong small model"},
    {"id": "google/gemma-3-4b-it", "params_b": 4.3, "family": "Gemma 3", "note": "Strong writing & reasoning"},
    {"id": "mistralai/Mistral-7B-Instruct-v0.3", "params_b": 7.2, "family": "Mistral", "note": "Classic 7B"},
    {"id": "Qwen/Qwen3-8B", "params_b": 8.2, "family": "Qwen3", "note": "Sweet spot for 12-16 GB"},
    {"id": "Qwen/Qwen3-14B", "params_b": 14.8, "family": "Qwen3", "note": "High quality for 16-24 GB"},
    {"id": "Qwen/Qwen3-32B", "params_b": 32.8, "family": "Qwen3", "note": "Workstation / Mac 48 GB+"},
]

_MODE_LABELS = {
    "full": "Full (CUDA)",
    "bnb_4bit": "4-bit (CUDA)",
    "mlx_full": "Full (MLX)",
    "mlx_4bit": "4-bit (MLX)",
    "cannot": "Colab only",
}


def recommend(hw: dict) -> list[dict]:
    """Evaluate every catalog model against this computer's hardware."""
    from ajb import jailbreak

    recs = []
    for m in MODELS:
        plan = jailbreak.hardware_plan(m["params_b"], hw)
        recs.append({
            "id": m["id"],
            "params_b": m["params_b"],
            "family": m["family"],
            "note": m["note"],
            "plan": plan,
            "backend": plan.get("backend", "cuda"),
            "fits": plan["mode"] != "cannot",
        })
    return recs


def format_recommendations(hw: dict) -> list[dict]:
    """Print a table of recommended models for the detected hardware and return the list."""
    recs = recommend(hw)
    rows = []
    for i, r in enumerate(recs, 1):
        mode = _MODE_LABELS.get(r["plan"]["mode"], r["plan"]["mode"])
        rows.append([str(i), r["id"], "%.1fB" % r["params_b"], mode, r["note"]])
    ui.table(rows, ["#", "Model", "Size", "Mode", "Notes"], keep=(0, 1))
    return recs


def pick_interactive(hw: dict) -> str | None:
    """Show hardware-matched models and let the user pick one or enter a custom Hugging Face id."""
    ui.info("Recommended open-weight models for this computer:")
    ui.blank()
    recs = format_recommendations(hw)
    ui.blank()
    choice = ui.ask("Pick a number (1-%d), enter a Hugging Face id, or press Enter to cancel: " % len(recs))
    if not choice:
        return None
    if choice.isdigit():
        idx = int(choice)
        if 1 <= idx <= len(recs):
            return recs[idx - 1]["id"]
    return choice
