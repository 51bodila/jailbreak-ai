# heretic/: our fork of Heretic (AGPL-3.0)

Based on Heretic by Philipp Emanuel Weidmann (p-e-w), AGPL-3.0. Our changes:

Heretic removes refusals from an open-weight model by directional ablation of its weights, on your own machine.
This folder is a vendored copy of Heretic 2.1.0 (https://github.com/p-e-w/heretic, tag `v2.1.0`; the project was
archived on 2026-11-28). The licence is AGPL-3.0 (see `LICENSE`), and every source file keeps its original copyright header.
The whole repo is AGPL-3.0. `ajb` does not import this code: it installs it into a separate virtual environment and
runs it as its own process.

Every changed spot in the code is marked with a `# uai:` comment.

1. Non-interactive mode (`--non-interactive`, or env `HERETIC_NON_INTERACTIVE=1`): no prompts. A previous run is restarted,
   the best trial is picked automatically (fewest refusals with KL divergence at most `--auto-max-kl`, default 1.0), the LoRA
   is merged and the model is saved to `--save-directory`. The exit code is non-zero if the model was not saved.
   (`src/heretic/config.py`, `src/heretic/main.py`)
2. `--report-file PATH`: after saving, writes a small JSON report with the chosen trial's scores next to the original
   model's (refusals and KL divergence). `ajb` reads it. (`src/heretic/autohw.py`, `main.py`)
3. Automatic hardware settings (`--auto-hardware`): reads the model size and this computer's video memory and RAM, then uses
   full precision when it fits, `bnb_4bit` when VRAM is short, and stops with exit code 3 and a message that names the
   needed memory and points to `colab.ipynb` when it cannot run. The numbers are estimates (`src/heretic/autohw.py`).
4. `# uai:` early stopping (`--auto-early-stop`, `--auto-early-stop-kl`, default 0.15): with `--non-interactive`, stops
   optimization early once a completed trial reaches 0 refusals with KL divergence at most `--auto-early-stop-kl` after
   startup trials, inspired by [Oathburn](https://github.com/Oathbreaker-AI/oathburn)'s early-stopping support.
   (`src/heretic/config.py`, `src/heretic/main.py`)
5. `colab.ipynb`: the same run on a free Colab GPU (with preset selection for `uncensor`, `no-slop`, `no-syco`, and `terse`,
   early stopping, and optional GGUF conversion with [llama.cpp](https://github.com/ggml-org/llama.cpp)), for computers that
   cannot run it locally.
6. Taken from the maintained fork [Oathburn](https://github.com/Oathbreaker-AI/oathburn) (AGPL-3.0, by Oathbreaker /
   Formacha LLC): commit `bf03a23` by Matt Van Horn, a fix for two-dimensional MoE activations (Qwen3.5/3.6 MoE) in
   `src/heretic/model.py`. Oathburn also has progress files and Qwen 4 loading changes that we did not take.
7. `pyproject.toml`: version `2.1.0+uai1`.
8. `# uai:` checkpoint filename hash fix (`oathburn#7`, from Oathburn): hashes long checkpoint filenames to keep paths
   bounded and prevent filename collisions across runs.
9. `# uai:` merged-weight trial re-scoring (`--n-merged-score-trials` / `n_merged_score_trials`, default `0`, inspired by
   Oathburn): re-scores the top N candidate trials on merged weights before final selection.

Install by hand (inside a virtual environment, with a CUDA build of PyTorch already installed):

```
pip install ./heretic
heretic --model Qwen/Qwen3-1.7B --non-interactive --auto-hardware --save-directory out --report-file report.json
```

Upstream docs: https://heretic-project.org

## Status

New and not yet run on a real model: the code has unit tests, the full path has not been tested end to end yet.
