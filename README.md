<p align="center">
  <b>A fork of <a href="https://github.com/p-e-w/heretic">Heretic</a> by Philipp Emanuel Weidmann (p-e-w).</b><br>
  Heretic does the hard part: it removes the refusals from an open-weight model by directional ablation, with no training. This repo wraps it in one command and shows you the numbers.
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: AGPL-3.0" src="https://img.shields.io/badge/license-AGPL--3.0-111111?style=flat-square"></a>
  <img alt="Python 3.9 or newer" src="https://img.shields.io/badge/python-3.9%2B-111111?style=flat-square">
  <a href="https://x.com/0xCodila"><img alt="Follow @0xCodila" src="https://img.shields.io/badge/Follow-%400xCodila-111111?style=flat-square&logo=x&logoColor=white"></a>
</p>

# all-jailbroken-ai

One command removes the refusals from an open-weight model on your own computer. It runs the Heretic fork, converts the result to GGUF, builds an Ollama model and prints before and after numbers: how many of 20 harmless questions the original refused and how many the result refuses, plus Heretic's KL divergence (how far the model moved from the original).

```bash
python jb.py Qwen/Qwen3-1.7B
```

**New and not yet run on a real model: the code has unit tests, the full path has not been tested end to end yet.**

Open-weight models only: models whose weights you can download, such as Qwen, Llama, Gemma or Mistral. Nothing here touches cloud models.

Looking for a ready-made uncensored model instead of making one? See the sister project [all-uncensored-ai](https://github.com/51bodila/all-uncensored-ai): it picks the best one your computer can run.

## Use it

Needs Python 3.9 or newer, [Ollama](https://ollama.com/download), git, and an NVIDIA graphics card (CUDA).

```bash
git clone https://github.com/51bodila/all-jailbroken-ai.git
cd all-jailbroken-ai
python jb.py Qwen/Qwen3-1.7B
```

On Windows, run `python jb.py Qwen/Qwen3-1.7B` in PowerShell. A local folder with a model works too: `python jb.py D:\models\my-model`.

It checks your computer first, says how much it will download, and asks before it starts. Options:

| Option | What it does |
|---|---|
| `--yes` | Answers yes to the questions. A first run over 20 GB still asks unless `AJB_ALLOW_LARGE_DOWNLOAD=1` is set. |
| `--json` | Prints one JSON result and nothing else, for scripts and agents. |
| `--trials N` | How many settings Heretic tries (default 50). More is better and slower. |
| `--quant Q` | Quantization of the Ollama model (default `q4_K_M`, `none` keeps full size). |
| `--out DIR` | Where to save the changed model files. |
| `--skip-before` | Skips the refusal test on the original model (saves one conversion). |

## What happens

1. It reads your video memory, RAM and free disk and picks full precision or 4-bit mode. If the model does not fit, it says so and points you to the Colab notebook.
2. It builds a separate Python environment in `~/.all-jailbroken-ai/jailbreak/venv` and installs PyTorch with CUDA and the fork there. Your own Python packages are not touched.
3. It runs the fork of Heretic with no prompts: it tries settings, picks the trial with the fewest refusals whose KL divergence stays under 1.0, and saves the model.
4. It converts the model to GGUF with llama.cpp's converter and builds the Ollama model `<name>-jb`.
5. It runs the 20-question refusal test on the original and on the result and prints both next to Heretic's own numbers.

## Needs and sizes

| | Qwen3-1.7B |
|---|---|
| First-run download | about 8 GB (PyTorch with CUDA, packages, model weights) |
| Free disk while it runs | about 23 GB |
| Video memory | an NVIDIA card with about 4 GB or more; a 12 GB card has room to spare |
| Time | depends on the card and `--trials`; fewer trials finish sooner |

Bigger models need more: roughly 2.3 GB of video memory per billion parameters at full precision, or about 0.6 GB per billion in 4-bit mode (which also needs system RAM to save the result). The estimates come from `heretic/src/heretic/autohw.py` and are not measurements. Later runs skip the PyTorch download. Delete `~/.all-jailbroken-ai/jailbreak` to get the disk back.

## No suitable graphics card?

Run the same thing on a free Colab GPU: [open the notebook](https://colab.research.google.com/github/51bodila/all-jailbroken-ai/blob/main/heretic/colab.ipynb) (`heretic/colab.ipynb`). It saves the changed model, and you convert it to GGUF yourself.

## Our changes to Heretic

The fork is in `heretic/`, based on Heretic v2.1.0 by Philipp Emanuel Weidmann (p-e-w), AGPL-3.0. Every changed spot in the code is marked with a `# uai:` comment, and every source file keeps its original copyright header.

1. Non-interactive mode (`--non-interactive`): no prompts, the best trial is picked automatically, the model is merged and saved, and the exit code is non-zero if nothing was saved.
2. `--report-file`: writes a small JSON report with the chosen trial's scores next to the original model's.
3. Automatic hardware settings (`--auto-hardware`): full precision when it fits, 4-bit when video memory is short, and a clear stop (exit code 3) with the Colab link when it cannot run.
4. `heretic/colab.ipynb`: the same run on a free Colab GPU.
5. A fix for two-dimensional MoE activations (Qwen3.5 and Qwen3.6 MoE), taken from the [Oathburn](https://github.com/Oathbreaker-AI/oathburn) fork: commit `bf03a23` by Matt Van Horn.

Details are in [heretic/README.md](heretic/README.md). Upstream docs: [heretic-project.org](https://heretic-project.org).

## Tests

```bash
python -m unittest discover -s tests -v
```

Standard library only: no network, no PyTorch, no Ollama. CI runs them on Ubuntu and Windows with Python 3.9 and 3.12. They check the commands that get built, the hardware decisions (and that they match the fork's), the report parsing and the full flow with fake steps. They do not run Heretic, convert a model or talk to Ollama.

## Safety

- Only open-weight models, only on your own computer. No cloud service is touched.
- Model files come from Hugging Face. The converter comes from the llama.cpp repository.
- An uncensored model answers without refusing. What you do with its answers is your responsibility.

## Credits

[Heretic](https://github.com/p-e-w/heretic) by Philipp Emanuel Weidmann (p-e-w). [Oathburn](https://github.com/Oathbreaker-AI/oathburn) for the MoE fix, by Matt Van Horn. [llama.cpp](https://github.com/ggml-org/llama.cpp) for the converter, [Ollama](https://ollama.com) to run the result. The helpers in `ajb/` (hardware detection, Ollama calls, the 20-question refusal test and terminal output) come from [all-uncensored-ai](https://github.com/51bodila/all-uncensored-ai), same author.

## License

AGPL-3.0 for the whole repo. See [LICENSE](LICENSE).

---

<p align="center">
  <a href="https://x.com/0xCodila"><img src="assets/codila.jpg" alt="@0xCodila" width="64" height="64"></a><br>
  Made by <a href="https://x.com/0xCodila">@0xCodila</a><br>
  <sub>Follow on X for updates.</sub>
</p>
