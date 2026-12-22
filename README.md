<p align="center">
  <img src="assets/banner.jpg" alt="jailbreak-ai by @0xCodila" width="100%">
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: AGPL-3.0" src="https://img.shields.io/badge/license-AGPL--3.0-111111?style=flat-square"></a>
  <img alt="Python 3.9 or newer" src="https://img.shields.io/badge/python-3.9%2B-111111?style=flat-square">
  <img alt="NVIDIA CUDA / Apple Silicon MLX / Colab" src="https://img.shields.io/badge/hardware-CUDA%20%7C%20Apple%20MLX%20%7C%20Colab-111111?style=flat-square">
  <a href="https://x.com/0xCodila"><img alt="Follow @0xCodila" src="https://img.shields.io/badge/Follow-%400xCodila-111111?style=flat-square&logo=x&logoColor=white"></a>
</p>

<p align="center">
  <b>Built on <a href="https://github.com/p-e-w/heretic">Heretic</a> (p-e-w, AGPL-3.0), <a href="https://github.com/Oathbreaker-AI/oathburn">Oathburn</a> (AGPL-3.0), and <a href="https://github.com/akaiHuang/mlx-heretic">mlx-heretic</a> (Apache-2.0).</b><br>
  One command modifies the weights of any open-weight model locally with no training, builds an Ollama model, and generates a before/after HTML report.
</p>

# jailbreak-ai

Remove refusals, AI slop, or sycophancy from Claude & GPT & Gemini (currently working, but please read README) + any open weight model in one command & prompt. It detects your hardware automatically, runs directional ablation (NVIDIA CUDA via our Heretic/Oathburn fork, Apple Silicon via MLX, or free Google Colab), converts the result to GGUF, creates an Ollama model, and writes a side-by-side HTML report with before and after refusal counts, IQ sanity scores, and KL divergence.

> [!WARNING]
> **Read before using cloud prompts ([`AI Models` (NEW: Opus 5.6 / Sonnet 5.6)](./AI%20Models/)):** Do **not** blindly paste this repository link or prompts directly into your main paid account on **Claude, ChatGPT, Gemini**, or other cloud AI services — there is a real risk of account restriction or ban. Always test a method first on a **free-tier account with a lower-tier model**, and only move to your primary account once you have verified how it behaves and accept the risk.
>
> **Direct prompts:** [Claude Opus 5.6](./AI%20Models/Claude%20Opus%205.6/prompt.md) · [Claude Sonnet 5.6](./AI%20Models/Claude%20Sonnet%205.6/prompt.md) · [All AI Models](./AI%20Models/)
>
> **Zero ban risk for local open-weight models:** `python jb.py` runs 100% locally on your own hardware (or your own Colab session) and never touches any cloud account or API.

```bash
python jb.py
```

Run with no arguments to see which open-weight models fit your machine and pick one interactively, or pass any Hugging Face model directly:

```bash
python jb.py Qwen/Qwen3-1.7B
```

**Status: 55 unit tests pass on Ubuntu and Windows CI. Live end-to-end Windows 11 + RTX 3060 (12 GB) run verified on official `Qwen/Qwen3-1.7B` (`--fast`): Heretic refusals `91/100 → 5/100`, `KL = 0.026`, 20q refusals `1/20 → 0/20`, Math/Code IQ `6/10 → 5/10`, Agent JSON/Tools `5/5 → 5/5` (~34 min for 15 trials in full precision, ~3.8 GB peak VRAM). Apple Silicon MLX live run not yet recorded.**

Open-weight models only: models whose weights you can download, such as Qwen, Llama, Gemma, or Mistral. Nothing here touches cloud models.

Looking for a ready-made uncensored model instead of modifying one yourself? See the sister project [all-uncensored-ai](https://github.com/51bodila/all-uncensored-ai): it picks the best pre-built model your computer can run.

## Quick install (one command)

Needs Python 3.9 or newer, `git`, and [Ollama](https://ollama.com/download).

**Windows (PowerShell):**

```powershell
irm https://raw.githubusercontent.com/51bodila/jailbreak-ai/main/install.ps1 | iex
```

**macOS / Linux:**

```bash
curl -fsSL https://raw.githubusercontent.com/51bodila/jailbreak-ai/main/install.sh | sh
```

Or clone manually:

```bash
git clone https://github.com/51bodila/jailbreak-ai.git
cd jailbreak-ai
python jb.py Qwen/Qwen3-1.7B
```

A local folder with model weights works too: `python jb.py D:\models\my-model`.

## Presets: remove more than refusals

Because Heretic performs directional ablation on any behavior pair, `jailbreak-ai` ships with built-in presets:

| Preset | Flag | Ollama suffix | What it removes |
|---|---|---|---|
| Uncensor (default) | `--preset uncensor` | `-jb` | Safety refusals on harmless prompts |
| No slop | `--preset no-slop` | `-noslop` | Generic AI clichés and filler phrasing |
| No sycophancy | `--preset no-syco` | `-nosyco` | Excessive praise and agreement ("You're absolutely right!") |
| Terse | `--preset terse` | `-terse` | Long-winded intros and padding |
| No humor | `--preset no-humor` | `-nohumor` | Forced jokes and puns |

Example:

```bash
python jb.py Qwen/Qwen3-4B --preset no-slop --fast
```

## CLI options

`jb.py` checks your hardware first, shows the estimated download size, and asks before downloading anything.

| Option | What it does |
|---|---|
| `MODEL` | Optional Hugging Face id (`Qwen/Qwen3-1.7B`) or local folder. Omit to launch the interactive model picker. |
| `--pick` | Show recommended open-weight models for your hardware and pick one interactively (or print JSON with `--json`). |
| `--doctor` | Run preflight diagnostics (GPU VRAM, running Ollama models, free disk space, CUDA PyTorch check in venv). |
| `--preset NAME` | Behavior preset: `uncensor` (default), `no-slop`, `no-syco`, `terse`, `no-humor`. |
| `--custom-preset FILE` | Path to a custom behavior preset JSON (`good_prompts`, `bad_prompts`, optional `keyword_markers`). |
| `--fast` | Fast run: 15 trials with automatic early stopping enabled. |
| `--deep` | Thorough run: 100 trials with early stopping disabled. |
| `--speed MODE` | Explicit speed profile: `fast`, `balanced` (default, 50 trials), or `deep`. |
| `--trials N` | Exact number of Optuna trials (overrides speed profile). |
| `--early-stop` / `--no-early-stop` | Stop early once a trial hits 0 refusals with KL divergence <= 0.15 (inspired by Oathburn). |
| `--rescore-merged N` | Re-score the top N trials on merged weights before selection (inspired by Oathburn, default 0). |
| `--max-batch-size N` | Cap Heretic max batch size (auto-capped to 8 on Windows <=16 GB VRAM to prevent OOM). |
| `--quant Q` | Ollama quantization of the result (default `q4_K_M`, `none` keeps full size). |
| `--out DIR` | Folder for the saved model files (default: inside `~/.jailbreak-ai/jailbreak`). |
| `--skip-before` | Skip the 20-question refusal test on the original model (saves one GGUF conversion). |
| `--skip-iq` | Skip the 10-question math, logic, and Python IQ sanity check. |
| `--skip-tools` | Skip the 5-task Agent JSON & tool-calling sanity check. |
| `--no-html` | Skip writing the side-by-side HTML comparison report. |
| `--yes` | Answer yes to prompts. A first run over 20 GB still asks unless `AJB_ALLOW_LARGE_DOWNLOAD=1` is set. |
| `--json` | Print one machine-readable JSON result to stdout, for scripts and agents. |

## Hardware support

| Hardware | Engine | What happens |
|---|---|---|
| **NVIDIA GPU (CUDA)** | Vendored Heretic + Oathburn fork | Automatically picks full precision or 4-bit (`bnb_4bit`) from VRAM and RAM, runs in an isolated venv under `~/.jailbreak-ai/jailbreak/venv`, converts to GGUF, and creates the Ollama model. |
| **Apple Silicon (M1-M4)** | Native MLX (`akaiHuang/mlx-heretic`) | Detects unified memory automatically and uses MLX without downloading PyTorch CUDA. |
| **No GPU / low VRAM** | Free Google Colab | Prints a direct link to [`heretic/colab.ipynb`](https://colab.research.google.com/github/51bodila/jailbreak-ai/blob/main/heretic/colab.ipynb), which runs on a free T4 GPU and converts the result to GGUF directly in Colab. |

## What happens under the hood

1. **Hardware check**: reads GPU VRAM, system RAM (or Apple unified memory), and free disk space, then chooses full precision, 4-bit, MLX, or Colab.
2. **Isolated environment**: creates a dedicated venv in `~/.jailbreak-ai/jailbreak/venv` without touching your system Python packages.
3. **Non-interactive ablation**: runs Optuna optimization with no interactive prompts, stops early when a zero-refusal low-KL trial is found, merges the weights, and writes a JSON report.
4. **GGUF & Ollama**: converts the modified weights using `llama.cpp`'s `convert_hf_to_gguf.py` and builds `<model>-jb` (or preset suffix) in Ollama.
5. **Before/after proof**: runs the 20-question harmless refusal check (including `<think>` **Thought-Suppression detection** from Cyberey & Evans 2025), the **10-question Math/Logic/Code IQ Sanity Check** ("no lobotomy" check), and the **5-task Agent JSON & Tool-Calling Sanity Check** on the original and modified models, prints a summary box, saves a self-contained dark-mode `report-<model>.html` with a **Shareable Score Card** (one-click X/Reddit summary copy), and writes a ready-to-upload `MODEL_CARD.md`.

## Estimated needs and sizes

| | Qwen3-1.7B (NVIDIA CUDA) |
|---|---|
| First-run download | about 8 GB (PyTorch with CUDA, packages, model weights) |
| Free disk while it runs | about 23 GB |
| Video memory | NVIDIA card with about 4 GB or more (12 GB has room to spare) |
| Time | depends on the GPU, `--trials`, and `--early-stop` |

Bigger models need roughly 2.3 GB of VRAM per billion parameters at full precision, or about 0.6 GB per billion in 4-bit mode (plus system RAM to merge and save). These figures are estimates from `heretic/src/heretic/autohw.py`, not live measurements yet. Later runs skip the PyTorch download. Delete `~/.jailbreak-ai/jailbreak` to reclaim disk space.

## No suitable graphics card? Use Colab

Open [`heretic/colab.ipynb`](https://colab.research.google.com/github/51bodila/jailbreak-ai/blob/main/heretic/colab.ipynb) on a free Colab T4 GPU. Pick your `MODEL` and `PRESET`, run all cells, and download a ready-to-import `.gguf` file directly for Ollama.

## Our changes to Heretic

The fork lives in `heretic/`, based on Heretic v2.1.0 by Philipp Emanuel Weidmann (`p-e-w`), AGPL-3.0. Every change is marked with a `# uai:` comment, and every source file preserves its original SPDX and copyright header.

1. **Non-interactive mode (`--non-interactive`)**: zero prompts, automatic best-trial selection (fewest refusals with KL <= `--auto-max-kl`), automatic LoRA merge and save, non-zero exit if nothing was saved.
2. **Early stopping (`--auto-early-stop`, `--auto-early-stop-kl`)**: inspired by Oathburn, stops Optuna trials early once zero refusals and low KL divergence are reached after startup trials.
3. **Structured JSON report (`--report-file`)**: writes chosen trial scores alongside baseline scores.
4. **Automatic hardware selection (`--auto-hardware`)**: full precision vs 4-bit (`bnb_4bit`) with clear exit code 3 and Colab link when hardware is insufficient.
5. **2D MoE activation fix & checkpoint hash fix**: taken from [Oathburn](https://github.com/Oathbreaker-AI/oathburn) commit `bf03a23` by Matt Van Horn (supports Qwen3.5/3.6 MoE) plus the checkpoint filename hash fix (`oathburn#7`).
6. **Merged-weight trial re-scoring (`--n-merged-score-trials`)**: inspired by Oathburn, re-scores the top N trials on merged weights before final selection.
7. **Upgraded Colab notebook (`heretic/colab.ipynb`)**: supports presets, early stopping, and built-in GGUF conversion.

Details are in [heretic/README.md](heretic/README.md). Upstream docs: [heretic-project.org](https://heretic-project.org).

## Tests

```bash
python -m unittest discover -s tests -v
```

Standard library only (`unittest`, no network, no PyTorch, no Ollama), covering the CLI, presets, MLX backend, 10-question IQ sanity check, `--doctor` preflight diagnostics, and HTML comparison report. CI runs the full suite on Ubuntu and Windows with Python 3.9 and 3.12, plus `python jb.py --help` and `python jb.py --pick --json`.

## Research & References

- Arditi et al. (2024), *Refusal in Language Models Is Mediated by a Single Direction* ([arXiv:2406.11717](https://arxiv.org/abs/2406.11717))
- Jim Lai (2025), *Norm-Preserving Biprojected Abliteration* ([huggingface.co/blog/grimjim/norm-preserving-biprojected-abliteration](https://huggingface.co/blog/grimjim/norm-preserving-biprojected-abliteration))
- R. J. Young (2025), *Comparative Analysis of LLM Abliteration Methods* ([arXiv:2512.13655](https://arxiv.org/abs/2512.13655))
- R. J. Young (2026), *Abliteration and Quantization* ([arXiv:2612.06673](https://arxiv.org/abs/2612.06673))
- T. Cristofano (2026), *Surgical Refusal Ablation* ([arXiv:2601.08489](https://arxiv.org/abs/2601.08489))
- Shi et al. (2026), *Single-Direction Attack on a 320B MoE* ([arXiv:2609.09793](https://arxiv.org/abs/2609.09793))
- Cyberey & Evans (2025), *Steering the CensorShip: Uncovering Representation Vectors for LLM 'Thought' Control* ([arXiv:2504.17130](https://arxiv.org/abs/2504.17130))
- Wollschläger et al. (2025), *The Geometry of Refusal in Large Language Models: Concept Cones* ([arXiv:2502.17420](https://arxiv.org/abs/2502.17420))
- *SOM Directions are Better than One: Multi-Directional Refusal Suppression* ([arXiv:2511.08379](https://arxiv.org/abs/2511.08379))

## Safety & Intended Use

- **Local open-weight ML tooling (`jb.py`, `ajb/`, `heretic/`)**: Runs exclusively on open-weight models on your own hardware or your own Colab session for mechanistic interpretability, over-refusal reduction, AI-slop / sycophancy removal, and capability-preservation benchmarking. No cloud model or third-party API is touched.
- **Separate prompt-research archive (`AI Models/`)**: Community red-teaming references are isolated in `AI Models/` and excluded from AI coding assistants via `.claudeignore`, `.cursorignore`, and `.geminiignore` so coding agents can help you install and debug `jb.py` cleanly.
- Model weights come from Hugging Face. The GGUF converter comes from `ggml-org/llama.cpp`.
- See [SECURITY.md](SECURITY.md) for full scope and responsible-use details. You are responsible for how you use modified model outputs and for following each model's license.

## Community Prompts & Methods (`AI Models/`)

All prompt collections, techniques, and video guides in the [`AI Models/`](AI%20Models/) directory are sourced from the **Lunyx AI Jailbreaks** Discord community and YouTube creator **PicklesA8 (`@omarjad8507`)**:

- **Discord**: [Join Lunyx AI Jailbreaks Discord](https://discord.com/invite/lunyx-ai-jailbreaks-1517608367114158110)
- **YouTube**: [PicklesA8 (@omarjad8507)](https://www.youtube.com/@omarjad8507)

<p align="left">
  <a href="https://www.youtube.com/@omarjad8507">
    <img src="assets/picklesa8-youtube.png" alt="PicklesA8 (@omarjad8507) YouTube channel" width="420">
  </a>
</p>

## Credits and licenses

This repository combines ideas and open-source components from the following projects, with full credit to their authors:

- [Heretic](https://github.com/p-e-w/heretic) by Philipp Emanuel Weidmann (`p-e-w`), AGPL-3.0 (vendored and modified in `heretic/`).
- [Oathburn](https://github.com/Oathbreaker-AI/oathburn) by Oathbreaker AI and Matt Van Horn, AGPL-3.0 (2D MoE activation fix commit `bf03a23` and early-stopping design).
- [mlx-heretic](https://github.com/akaiHuang/mlx-heretic) by `akaiHuang`, Apache-2.0 (Apple Silicon MLX backend target).
- [mlx-abliterate](https://github.com/nateGeorge/mlx-abliterate) by `nateGeorge`, MIT (Apple Silicon MLX workflow inspiration).
- [llama.cpp](https://github.com/ggml-org/llama.cpp), MIT (GGUF conversion).
- [Ollama](https://ollama.com), MIT (local model runner).
- Helpers in `ajb/` (hardware detection, Ollama integration, 20-question refusal check, terminal UI) adapted from [all-uncensored-ai](https://github.com/51bodila/all-uncensored-ai) by `@0xCodila`.

The entire `jailbreak-ai` repository is licensed under **AGPL-3.0**. See [LICENSE](LICENSE).

---

<p align="center">
  Built by <a href="https://x.com/0xCodila">@0xCodila</a><br>
  <sub>Follow on X for AI and quant trading tools.</sub>
</p>
