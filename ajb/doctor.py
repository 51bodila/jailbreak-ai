"""Environment & hardware preflight diagnostics for jailbreak-ai."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

from ajb import detect, ollama, state, ui

GIB = 1024 ** 3


def _default_venv_dir() -> Path:
    return Path(state.HOME) / "jailbreak" / "venv"


def _venv_python(venv: Path | str | None = None) -> Path:
    v = Path(venv) if venv is not None else _default_venv_dir()
    if os.name == "nt":
        return v / "Scripts" / "python.exe"
    return v / "bin" / "python"


def check_venv_cuda(venv: Path | str | None = None) -> dict:
    """Check whether the Heretic venv exists and has CUDA-enabled PyTorch."""
    py = _venv_python(venv)
    if not py.is_file():
        return {
            "venv_ready": False,
            "cuda_available": None,
            "torch_version": None,
            "note": "Environment will be created on first run.",
        }

    kwargs: dict = {}
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    cmd = [str(py), "-c", "import torch; print(torch.__version__, torch.cuda.is_available())"]
    try:
        r = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL,
            timeout=15,
            universal_newlines=True,
            encoding="utf-8",
            errors="replace",
            **kwargs,
        )
    except subprocess.TimeoutExpired:
        return {
            "venv_ready": True,
            "cuda_available": False,
            "torch_version": None,
            "note": "Timed out probing PyTorch in venv.",
        }
    except (OSError, ValueError, subprocess.SubprocessError) as e:
        return {
            "venv_ready": True,
            "cuda_available": False,
            "torch_version": None,
            "note": "Could not run venv Python: %s" % e,
        }

    if r.returncode != 0:
        err = (r.stderr or r.stdout or "").strip().splitlines()
        detail = err[-1] if err else "exit %d" % r.returncode
        return {
            "venv_ready": True,
            "cuda_available": False,
            "torch_version": None,
            "note": "PyTorch import failed in venv (%s)." % detail,
        }

    out = (r.stdout or "").strip().splitlines()
    last = out[-1].strip() if out else ""
    parts = last.split()
    torch_ver = parts[0] if parts else None
    cuda_ok = len(parts) >= 2 and parts[1].lower() == "true"

    if torch_ver and ("+cpu" in torch_ver.lower() or not cuda_ok):
        note = (
            "CPU-only PyTorch (%s) detected or CUDA unavailable (cuda_available=%s). "
            "Delete the venv and re-run to install CUDA PyTorch." % (torch_ver, cuda_ok)
        )
    elif cuda_ok:
        note = "PyTorch %s with CUDA available." % (torch_ver or "unknown")
    else:
        note = "CUDA is not available in venv (torch=%s)." % (torch_ver or "unknown")

    return {
        "venv_ready": True,
        "cuda_available": cuda_ok,
        "torch_version": torch_ver,
        "note": note,
    }


def ollama_loaded_models(timeout: float = 2.0) -> list[dict]:
    """Query local Ollama /api/ps (no proxy) for models currently loaded in VRAM. Never raises."""
    try:
        url = ollama.base_url().rstrip("/") + "/api/ps"
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(url, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", "replace"))
    except Exception:
        return []

    loaded: list[dict] = []
    for m in (data or {}).get("models") or []:
        if not isinstance(m, dict):
            continue
        name = m.get("name") or m.get("model") or ""
        try:
            vram_gb = round(float(m.get("size_vram") or 0) / GIB, 2)
        except (TypeError, ValueError):
            vram_gb = 0.0
        loaded.append({"name": str(name), "size_vram_gb": vram_gb})
    return loaded


def _is_apple_silicon(hw: dict) -> bool:
    if hw.get("mode") == "unified":
        return True
    return hw.get("os") == "macos" and str(hw.get("arch") or "").lower() in ("arm64", "aarch64")


def diagnose(hw: dict, venv: Path | str | None = None) -> dict:
    """Run preflight diagnostics and return a structured report."""
    checks: list[dict] = []
    recommendations: list[str] = []

    # 1. Python version (3.9+)
    py_ver = "%d.%d.%d" % sys.version_info[:3]
    if sys.version_info >= (3, 9):
        checks.append({"name": "Python", "status": "ok", "detail": "Python %s" % py_ver})
    else:
        checks.append({"name": "Python", "status": "fail", "detail": "Python %s (3.9+ required)" % py_ver})
        recommendations.append("Upgrade to Python 3.9 or newer.")

    # 2. Git in PATH
    git_exe = shutil.which("git")
    if git_exe:
        checks.append({"name": "Git", "status": "ok", "detail": git_exe})
    else:
        checks.append({"name": "Git", "status": "fail", "detail": "git not found in PATH"})
        recommendations.append("Install git (required to clone llama.cpp for GGUF conversion).")

    # 3. Ollama installed & server reachable
    oll_installed = ollama.installed()
    oll_up = ollama.server_up() if oll_installed else False
    if oll_installed and oll_up:
        ver = ollama.version()
        detail = "Running (v%s)" % ver if ver else "Running"
        checks.append({"name": "Ollama", "status": "ok", "detail": detail})
    elif oll_installed:
        checks.append({"name": "Ollama", "status": "warn", "detail": "Installed, server not reachable"})
        recommendations.append("Start Ollama (run 'ollama serve' or open the Ollama app).")
    else:
        checks.append({"name": "Ollama", "status": "warn", "detail": "Not installed"})
        recommendations.append("Install Ollama from https://ollama.com/download (or let ajb install it on first run).")

    # 4. Ollama loaded models + GPU / VRAM
    loaded = ollama_loaded_models() if oll_up else []
    gpus = hw.get("gpus") or []
    nvidia_gpus = [g for g in gpus if g.get("vendor") == "nvidia" and (g.get("vram_gb") or 0) > 0]
    apple_silicon = _is_apple_silicon(hw)

    if nvidia_gpus:
        total_vram = round(sum(float(g.get("vram_gb") or 0) for g in nvidia_gpus), 1)
        used_vals = [float(g["vram_used_gb"]) for g in nvidia_gpus if g.get("vram_used_gb") is not None]
        vram_used = round(sum(used_vals), 2) if used_vals else 0.0
        gpu_names = ", ".join("%s (%.1f GB)" % (g.get("name") or "NVIDIA GPU", float(g.get("vram_gb") or 0)) for g in nvidia_gpus)
        loaded_vram = [m for m in loaded if (m.get("size_vram_gb") or 0) > 0]

        if vram_used > 2.0 or loaded_vram:
            parts = [gpu_names]
            if vram_used > 2.0:
                parts.append("%.1f GB VRAM currently in use" % vram_used)
            if loaded_vram:
                names = ", ".join("%s (%.1f GB)" % (m["name"], m["size_vram_gb"]) for m in loaded_vram)
                parts.append("Ollama loaded: %s" % names)
            checks.append({"name": "GPU / VRAM", "status": "warn", "detail": "; ".join(parts)})
            for m in loaded_vram:
                if m.get("name"):
                    recommendations.append("Unload Ollama model to free VRAM: ollama stop %s" % m["name"])
            if vram_used > 2.0 and not loaded_vram:
                recommendations.append("Close GPU-heavy apps to free VRAM (%.1f GB of %.1f GB currently used)." % (vram_used, total_vram))
        else:
            detail = "%s (%.1f GB used)" % (gpu_names, vram_used) if used_vals else gpu_names
            checks.append({"name": "GPU / VRAM", "status": "ok", "detail": detail})
    elif apple_silicon:
        ram = float(hw.get("ram_gb") or 0)
        checks.append({"name": "GPU / VRAM", "status": "ok", "detail": "Apple Silicon unified memory (%.1f GB RAM)" % ram})
        for m in loaded:
            if m.get("name") and (m.get("size_vram_gb") or 0) > 0:
                recommendations.append("Unload Ollama model to free unified memory: ollama stop %s" % m["name"])
    else:
        checks.append({"name": "GPU / VRAM", "status": "fail", "detail": "No NVIDIA CUDA GPU or Apple Silicon found"})
        recommendations.append("Run on a cloud GPU with the free Colab notebook (heretic/colab.ipynb).")

    # 5. Free disk space
    disk = hw.get("free_disk_gb")
    if disk is None:
        checks.append({"name": "Disk space", "status": "warn", "detail": "Unknown free disk space"})
    else:
        disk_f = float(disk)
        if disk_f < 12.0:
            checks.append({"name": "Disk space", "status": "fail", "detail": "%.1f GB free (< 12 GB minimum)" % disk_f})
            recommendations.append("Free up disk space (23+ GB recommended, or at least 12 GB with --skip-before).")
        elif disk_f < 23.0:
            checks.append({"name": "Disk space", "status": "warn", "detail": "%.1f GB free (< 23 GB recommended)" % disk_f})
            recommendations.append("Disk space is tight (%.1f GB free). Use --skip-before to save ~10 GB." % disk_f)
        else:
            checks.append({"name": "Disk space", "status": "ok", "detail": "%.1f GB free" % disk_f})

    # 6. Venv CUDA status (on NVIDIA)
    if nvidia_gpus:
        vc = check_venv_cuda(venv)
        if not vc["venv_ready"]:
            checks.append({"name": "Venv CUDA", "status": "ok", "detail": vc["note"]})
        elif vc["cuda_available"]:
            checks.append({"name": "Venv CUDA", "status": "ok", "detail": vc["note"]})
        else:
            checks.append({"name": "Venv CUDA", "status": "fail", "detail": vc["note"]})
            recommendations.append("Rebuild the Heretic venv with CUDA-enabled PyTorch (delete %s and re-run)." % (venv or _default_venv_dir()))

    overall_ok = not any(c["status"] == "fail" for c in checks)
    return {
        "ok": overall_ok,
        "hardware": hw,
        "checks": checks,
        "ollama_loaded": loaded,
        "recommendations": recommendations,
    }


def _status_label(status: str) -> str:
    if status == "ok":
        return ui.style("OK", "green", "bold")
    if status == "warn":
        return ui.style("WARN", "yellow", "bold")
    return ui.style("FAIL", "red", "bold")


def print_doctor(report: dict) -> None:
    """Print a crisp diagnostic report using ui.box and ui.table."""
    hw = report.get("hardware") or {}
    summary = list(detect.spec_lines(hw)) if hw else []
    summary.append("Status:    %s" % ("Ready" if report.get("ok") else "Issues found"))
    ui.box("jailbreak-ai doctor", summary)
    ui.blank()

    rows = [
        [c.get("name", ""), _status_label(c.get("status", "")), c.get("detail", "")]
        for c in (report.get("checks") or [])
    ]
    if rows:
        ui.table(rows, ["Check", "Status", "Detail"], keep=(0, 1))

    loaded = report.get("ollama_loaded") or []
    if loaded:
        ui.blank()
        loaded_rows = [[m.get("name", ""), "%.2f GB" % float(m.get("size_vram_gb") or 0)] for m in loaded]
        ui.table(loaded_rows, ["Loaded Ollama Model", "VRAM"], keep=(0,))

    recs = report.get("recommendations") or []
    if recs:
        ui.blank()
        ui.box("Recommendations", ["- %s" % r for r in recs])
