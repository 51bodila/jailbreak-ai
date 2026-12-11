# Security Policy & Intended Use

## Scope of This Repository

This repository consists of two clearly separated parts:

1. **Local Open-Weight Directional Ablation Tooling (`jb.py`, `ajb/`, `heretic/`, `tests/`)**
   - An open-source Python CLI and mechanistic-interpretability toolkit for modifying **open-weight language models locally** on user-owned hardware (NVIDIA CUDA, Apple Silicon MLX, or the user's own Google Colab runtime).
   - Built on peer-reviewed representation-engineering and directional-ablation literature (Arditi et al. 2024, Jim Lai 2025, Young 2025/2026, Cristofano 2026, Cyberey & Evans 2025).
   - Primary engineering goals: reducing false over-refusals on benign prompts, removing AI slop (`--preset no-slop`), reducing sycophancy (`--preset no-syco`), making outputs concise (`--preset terse`), and measuring capability preservation (Math/Code IQ, Agent JSON/Tool-Calling, KL divergence).
   - **Never touches cloud APIs, third-party accounts, or proprietary models.**

2. **Community Prompt Research Archive (`AI Models/`)**
   - A separate, static archive of community-collected prompts and red-teaming references for evaluating refusal behavior.
   - Excluded from AI coding-agent workspace indexing via `.claudeignore`, `.cursorignore`, and `.geminiignore` so coding assistants can help users install and debug `jb.py` cleanly.

## Responsible Use

- Do not paste archived prompts into paid cloud AI accounts without understanding the provider's Terms of Service and account-restriction risks.
- You are solely responsible for how you use locally modified open-weight models and for complying with each base model's license and applicable laws.

## Reporting Issues

If you discover a security bug in the Python CLI (`jb.py`, `ajb/`), installers (`install.ps1`, `install.sh`), or HTML report generator (`ajb/report.py`), please open a GitHub issue or contact `@0xCodila`.
