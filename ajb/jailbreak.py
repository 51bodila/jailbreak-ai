"""ajb: remove the refusals from an open-weight model on this computer.

The work is done by Heretic (Philipp Emanuel Weidmann, AGPL-3.0), forked in heretic/ in this repo. This file
does not import it: it builds a separate virtual environment under ~/.jailbreak-ai/jailbreak/venv, installs
the fork there with pip, runs it as its own process, then turns the saved model into a GGUF file and builds
an Ollama model with `ollama create`.

Steps: check the hardware, say the download size, venv + pip, run heretic (non-interactive), convert to GGUF with
llama.cpp's convert_hf_to_gguf.py (cloned once into ~/.jailbreak-ai/jailbreak/llama.cpp, pip gguf in the venv),
quantize while creating the Ollama model, and compare the 20-question refusal test (refusals out of 20) on the
original and the result.

Only open-weight models. Nothing here touches cloud models.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

from ajb import catalog, doctor, iq, mlx_backend, modelfile, ollama, presets, refusal, report, state, tools_check, ui

ROOT = Path(__file__).resolve().parent.parent
FORK_DIR = ROOT / "heretic"
COLAB_NOTEBOOK = "heretic/colab.ipynb"
COLAB_URL = "https://colab.research.google.com/github/51bodila/jailbreak-ai/blob/main/heretic/colab.ipynb"
ORIGINAL_TMP_NAME = "ajb-original"
TORCH_INDEX = "https://download.pytorch.org/whl/cu128"
LLAMACPP_URL = "https://github.com/ggml-org/llama.cpp.git"
CONVERTER_PACKAGES = ["gguf", "sentencepiece", "safetensors", "protobuf"]
WINDOWS_EXTRA_PACKAGES = ["pip-system-certs"]
DEFAULT_TRIALS = 50
DEFAULT_QUANT = "q4_K_M"
MIN_PYTHON = (3, 10)
HF_API = "https://huggingface.co/api/models/"

# Same estimate as heretic/src/heretic/autohw.py (a test keeps the two in step). GB for P billion parameters.
FULL_FACTOR, FULL_FIXED = 2.0 * 1.15, 1.5
Q4_FACTOR, Q4_FIXED = 0.5 * 1.25, 1.5
MERGE_RAM_FACTOR, MERGE_RAM_FIXED = 2.0, 2.0
SAFE_VRAM_SHARE = 0.92

# Download size pieces in GB (estimates): PyTorch with CUDA, the other Python packages, llama.cpp sources.
TORCH_GB_CUDA, TORCH_GB_CPU, LIBS_GB, LLAMACPP_GB = 3.0, 0.3, 0.8, 0.1


def params_from_name(text):
    """Billions of parameters from a name like Qwen3-1.7B, 8x7B or 135M. None if there is no number."""
    s = str(text or "").lower()
    m = re.search(r"(?<![a-z0-9.])(\d+)x(\d+(?:\.\d+)?)b(?![a-z])", s)
    if m:
        return float(m.group(1)) * float(m.group(2))
    m = re.search(r"(?<![a-z0-9.])(\d+(?:\.\d+)?)b(?![a-z])", s)
    if m:
        return float(m.group(1))
    m = re.search(r"(?<![a-z0-9.])(\d+)m(?![a-z])", s)
    return float(m.group(1)) / 1000 if m else None


def num_ctx_for(budget_gb, size_gb):
    """Context length from the memory left after the weights (left = budget - size - 1.5)."""
    if budget_gb is None or size_gb is None:
        return 8192
    left = float(budget_gb) - float(size_gb) - 1.5
    if left < 1:
        return 8192
    if left < 3:
        return 16384
    if left < 6:
        return 32768
    return 65536


def jb_name(model, preset="uncensor"):
    """Ollama name of the result: the model's short name plus the preset suffix."""
    return slug(model) + presets.preset_suffix(preset)


def add_arguments(p):
    p.add_argument("model", nargs="?", default=None,
                   help="open-weight model: a Hugging Face id like Qwen/Qwen3-1.7B, or a folder (omit to pick)")
    p.add_argument("--preset", choices=list(presets.PRESETS.keys()), default="uncensor",
                   help="behavior preset to apply (default uncensor)")
    p.add_argument("--custom-preset", default=None, metavar="FILE",
                   help="path to a custom behavior preset JSON file (good_prompts / bad_prompts)")
    p.add_argument("--speed", choices=list(presets.SPEED_MODES.keys()), default=None,
                   help="optimization speed preset: fast (15), balanced (50), or deep (100)")
    p.add_argument("--fast", action="store_true",
                   help="fast mode: 15 trials with early stopping")
    p.add_argument("--deep", action="store_true",
                   help="deep mode: 100 trials without early stopping")
    p.add_argument("--trials", type=int, default=None,
                   help="how many settings Heretic tries (default %d; more is better and slower)" % DEFAULT_TRIALS)
    p.add_argument("--early-stop", dest="early_stop", action="store_true", default=None,
                   help="stop optimization early once 0 refusals and low KL are reached")
    p.add_argument("--no-early-stop", dest="early_stop", action="store_false",
                   help="disable early stopping and run all trials")
    p.add_argument("--pick", action="store_true",
                   help="show hardware-matched model recommendations and pick interactively")
    p.add_argument("--no-html", action="store_true",
                   help="skip generating the HTML report")
    p.add_argument("--out", default=None, help="folder for the saved model (default: inside ~/.jailbreak-ai/jailbreak)")
    p.add_argument("--quant", default=DEFAULT_QUANT,
                   help="Ollama quantization of the result (default %s, 'none' keeps full size)" % DEFAULT_QUANT)
    p.add_argument("--skip-before", action="store_true",
                   help="skip the refusal test on the original model (saves a conversion)")
    p.add_argument("--doctor", action="store_true",
                   help="diagnose hardware, CUDA venv, Ollama, and disk space, then exit")
    p.add_argument("--skip-iq", action="store_true",
                   help="skip the 10-question math/logic/code IQ sanity check")
    p.add_argument("--skip-tools", action="store_true",
                   help="skip the 5-question Agent JSON & tool-calling sanity check")
    p.add_argument("--rescore-merged", type=int, default=0, metavar="N",
                   help="re-score top N trials on merged weights in non-interactive mode (0 disables)")
    p.add_argument("--max-batch-size", type=int, default=None, metavar="N",
                   help="cap Heretic max batch size (auto-capped to 8 on Windows <=16 GB VRAM to prevent OOM)")


def resolve_args(args):
    """Apply --fast / --deep / --speed defaults to trials and early_stop without overriding explicit flags."""
    if getattr(args, "fast", False):
        speed = "fast"
    elif getattr(args, "deep", False):
        speed = "deep"
    elif getattr(args, "speed", None):
        speed = args.speed
    else:
        speed = "balanced"
    cfg = presets.SPEED_MODES[speed]
    if getattr(args, "trials", None) is None:
        args.trials = cfg["trials"]
    if getattr(args, "early_stop", None) is None:
        args.early_stop = cfg["early_stop"]
    return args


# ====================================================================== paths

def jb_home():
    return Path(state.HOME) / "jailbreak"


def venv_dir():
    return jb_home() / "venv"


def _bin(venv, name):
    v = Path(venv or venv_dir())
    return v / ("Scripts" if os.name == "nt" else "bin") / (name + (".exe" if os.name == "nt" else ""))


def venv_python(venv=None):
    return _bin(venv, "python")


def heretic_exe(venv=None):
    return _bin(venv, "heretic")


def llama_cpp_dir():
    return jb_home() / "llama.cpp"


def slug(text):
    s = re.sub(r"[^a-z0-9]+", "-", str(text).replace("\\", "/").rstrip("/").split("/")[-1].lower()).strip("-")
    return s or "model"


def out_dir(model, out=None):
    return Path(out).expanduser() if out else jb_home() / "out" / slug(model)


def fork_version(fork=None):
    """Version line of the fork's pyproject.toml, used to know when the venv is out of date."""
    try:
        text = (Path(fork or FORK_DIR) / "pyproject.toml").read_text(encoding="utf-8")
    except OSError:
        return ""
    m = re.search(r'^version\s*=\s*"([^"]+)"', text, re.M)
    return m.group(1) if m else ""


# ====================================================================== model argument and size

_REPO_RE = re.compile(r"^[A-Za-z0-9][\w.\-]*/[A-Za-z0-9][\w.\-]*$")


def valid_model(text):
    """A Hugging Face id (org/name) or an existing folder. Anything else is refused before any download."""
    t = (text or "").strip()
    if not t:
        return False
    if Path(t).expanduser().is_dir():
        return True
    return bool(_REPO_RE.match(t))


def params_from_files(folder):
    total = sum(f.stat().st_size for f in Path(folder).glob("*.safetensors"))
    return round(total / 2 / 1e9, 2) if total else None


def fetch_params_b(model, timeout=15):
    """Parameters in billions: from a local folder, the Hugging Face API, or the number in the name."""
    p = Path(model).expanduser()
    if p.is_dir():
        found = params_from_files(p)
        if found:
            return found
    else:
        try:
            req = urllib.request.Request(HF_API + model, headers={"User-Agent": "ajb"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                total = (json.loads(r.read().decode("utf-8")).get("safetensors") or {}).get("total")
            if total:
                return round(float(total) / 1e9, 2)
        except (OSError, ValueError, urllib.error.URLError):
            pass
    return params_from_name(str(model).replace("\\", "/").split("/")[-1])


# ====================================================================== hardware decision

def need_full_gb(params_b):
    return round(params_b * FULL_FACTOR + FULL_FIXED, 1)


def need_4bit_gb(params_b):
    return round(params_b * Q4_FACTOR + Q4_FIXED, 1)


def need_ram_4bit_gb(params_b):
    return round(params_b * MERGE_RAM_FACTOR + MERGE_RAM_FIXED, 1)


def nvidia_vram_gb(hw):
    vals = [float(g.get("vram_gb") or 0) for g in (hw.get("gpus") or []) if g.get("vendor") == "nvidia"]
    return max(vals) if vals else 0.0


def hardware_plan(params_b, hw):
    """{"mode": "full" | "bnb_4bit" | "mlx_full" | "mlx_4bit" | "cannot", "backend": "cuda" | "mlx", ...}."""
    if mlx_backend.is_apple_silicon(hw):
        return mlx_backend.mlx_plan(params_b, hw)
    vram, ram = nvidia_vram_gb(hw), float(hw.get("ram_gb") or 0)
    plan = {"mode": "cannot", "backend": "cuda", "params_b": params_b, "vram_gb": vram, "ram_gb": ram,
            "need_full_gb": need_full_gb(params_b), "need_4bit_gb": need_4bit_gb(params_b),
            "need_ram_4bit_gb": need_ram_4bit_gb(params_b), "reason": ""}
    usable = vram * SAFE_VRAM_SHARE
    if vram <= 0:
        plan["reason"] = "no NVIDIA graphics card (CUDA) was found"
    elif usable >= plan["need_full_gb"]:
        plan["mode"] = "full"
    elif usable >= plan["need_4bit_gb"] and ram >= plan["need_ram_4bit_gb"]:
        plan["mode"] = "bnb_4bit"
    elif usable >= plan["need_4bit_gb"]:
        plan["reason"] = ("the 4-bit model fits in video memory, but saving it needs about %.0f GB of free "
                          "system RAM and this computer has %.0f GB" % (plan["need_ram_4bit_gb"], ram))
    else:
        plan["reason"] = ("needs about %.0f GB of video memory (4-bit) and this computer has %.0f GB"
                          % (plan["need_4bit_gb"], vram))
    return plan


def cannot_run_message(plan, model):
    return ("This computer cannot remove the refusals of %s: %s.\n"
            "Needed: about %.0f GB of video memory at full precision, or about %.0f GB in 4-bit mode "
            "(plus %.0f GB of system RAM to save it). Found: %.0f GB video memory, %.0f GB RAM.\n"
            "Run it on a free Colab GPU instead: %s (the notebook is %s in this repo)."
            % (model, plan["reason"], plan["need_full_gb"], plan["need_4bit_gb"], plan["need_ram_4bit_gb"],
               plan["vram_gb"], plan["ram_gb"], COLAB_URL, COLAB_NOTEBOOK))


def download_gb(params_b, cuda=True):
    """First-run download: PyTorch, packages, the model weights in 16 bit, llama.cpp sources."""
    return round((TORCH_GB_CUDA if cuda else TORCH_GB_CPU) + LIBS_GB + params_b * 2.0 + LLAMACPP_GB, 1)


def disk_gb(params_b, cuda=True):
    """Free disk needed: the download, the saved model, the 16-bit GGUF, the quantized Ollama copy, and the
    same again for the original used in the before/after test."""
    weights = params_b * 2.0
    return round(download_gb(params_b, cuda) + weights * 2 + params_b * 0.65 + weights + params_b * 0.65, 1)


def disk_gb_skip_before(params_b, cuda=True):
    """Free disk needed when --skip-before is set (omits the temporary original model copy)."""
    weights = params_b * 2.0
    return round(download_gb(params_b, cuda) + weights * 2 + params_b * 0.65, 1)


# ====================================================================== commands (built, not run, in tests)

def venv_steps(py, venv, fork, cuda):
    """[(label, argv)] that create the venv and install PyTorch, the fork and the converter tools.
    `py` is the argv prefix of a Python 3.10+, for example [sys.executable]."""
    pip = [str(venv_python(venv)), "-m", "pip", "install"]
    steps = [("Creating the environment", list(py) + ["-m", "venv", str(venv)]),
             ("Updating pip", pip + ["--upgrade", "pip"])]
    if cuda:
        steps.append(("Installing PyTorch with CUDA (the big download)",
                      pip + ["torch", "torchvision", "--index-url", TORCH_INDEX]))
    steps.append(("Installing the Heretic fork", pip + [str(fork)]))
    conv_pkgs = list(CONVERTER_PACKAGES) + (list(WINDOWS_EXTRA_PACKAGES) if os.name == "nt" else [])
    steps.append(("Installing the GGUF converter tools", pip + conv_pkgs))
    return steps


def default_max_batch_size(hw, platform=None):
    """Guard against heretic#263 auto batch-size RAM blow-up on Windows consumer GPUs."""
    plat = platform if platform is not None else sys.platform
    if not str(plat).startswith("win"):
        return None
    vram = nvidia_vram_gb(hw or {})
    ram = float((hw or {}).get("ram_gb") or 0)
    if (vram > 0 and vram <= 16.0) or (ram > 0 and ram <= 32.0):
        return 8
    return None


def heretic_command(venv, model, save_dir, report_path, trials, early_stop=False, rescore_merged=0,
                    max_batch_size=None):
    cmd = [str(heretic_exe(venv)), "--model", model, "--non-interactive", "--auto-hardware",
           "--save-directory", str(save_dir), "--report-file", str(report_path),
           "--n-trials", str(int(trials)), "--n-startup-trials", str(max(5, int(trials) // 3))]
    if early_stop:
        cmd.append("--auto-early-stop")
    if rescore_merged and int(rescore_merged) > 0:
        cmd += ["--n-merged-score-trials", str(int(rescore_merged))]
    if max_batch_size and int(max_batch_size) > 0:
        cmd += ["--max-batch-size", str(int(max_batch_size))]
    return cmd


def snapshot_command(venv, model):
    return [str(venv_python(venv)), "-c",
            "import sys, huggingface_hub; print(huggingface_hub.snapshot_download(sys.argv[1]))", model]


def clone_command(dest):
    return ["git", "clone", "--depth", "1", LLAMACPP_URL, str(dest)]


def convert_command(venv, llama_dir, hf_dir, gguf):
    return [str(venv_python(venv)), str(Path(llama_dir) / "convert_hf_to_gguf.py"), str(hf_dir),
            "--outtype", "f16", "--outfile", str(gguf)]


def create_command(ollama_path, name, mf, quant):
    cmd = [str(ollama_path), "create", name, "-f", str(mf)]
    if quant and quant.lower() != "none":
        cmd += ["--quantize", quant]
    return cmd


def env_for_child(extra_env=None):
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    if extra_env:
        env.update({str(k): str(v) for k, v in extra_env.items()})
    return env


# ====================================================================== running things

class StepError(Exception):
    pass


def run_cmd(argv, cwd=None, capture=False, extra_env=None):
    """Run one command. Output goes to the terminal (to stderr in --json mode, see cmd). Returns (code, stdout)."""
    try:
        r = subprocess.run(argv, cwd=str(cwd) if cwd else None, env=env_for_child(extra_env),
                           capture_output=capture, text=True)
    except OSError as e:
        raise StepError("could not start %s: %s" % (argv[0], e))
    return r.returncode, (r.stdout if capture else "")


def find_python():
    """argv prefix of a Python 3.10+ to build the venv with: this one if new enough, else one on PATH."""
    if sys.version_info[:2] >= MIN_PYTHON:
        return [sys.executable]
    probe = "import sys; print(int(sys.version_info[:2] >= (%d, %d)))" % MIN_PYTHON
    cands = [[n] for n in ("python3.13", "python3.12", "python3.11", "python3.10", "python3", "python")]
    cands += [["py", "-3.%d" % v] for v in (13, 12, 11, 10)]
    for c in cands:
        if not shutil.which(c[0]):
            continue
        try:
            r = subprocess.run(c + ["-c", probe], capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.SubprocessError):
            continue
        if r.returncode == 0 and r.stdout.strip() == "1":
            return c
    return None


def venv_ready(venv=None, fork=None):
    marker = Path(venv or venv_dir()) / ".ajb-jailbreak"
    try:
        return marker.read_text(encoding="utf-8").strip() == fork_version(fork) and heretic_exe(venv).is_file()
    except OSError:
        return False


def mark_venv(venv=None, fork=None):
    (Path(venv or venv_dir()) / ".ajb-jailbreak").write_text(fork_version(fork), encoding="utf-8")


def ensure_venv(cuda, runner=None):
    runner = runner or run_cmd
    if venv_ready():
        return
    py = find_python()
    if not py:
        raise StepError("Python %d.%d or newer is needed to build the environment. Install it and run again."
                        % MIN_PYTHON)
    jb_home().mkdir(parents=True, exist_ok=True)
    for label, argv in venv_steps(py, venv_dir(), FORK_DIR, cuda):
        ui.info(label + "...")
        code, _ = runner(argv)
        if code != 0:
            raise StepError("%s failed (exit %s). Command: %s" % (label, code, " ".join(argv)))
    mark_venv()


def ensure_llama_cpp(runner=None):
    runner = runner or run_cmd
    d = llama_cpp_dir()
    if (d / "convert_hf_to_gguf.py").is_file():
        return d
    if not shutil.which("git"):
        raise StepError("git is needed once to fetch llama.cpp's converter. Install git, or clone %s into %s."
                        % (LLAMACPP_URL, d))
    ui.info("Fetching llama.cpp's converter (small)...")
    code, _ = runner(clone_command(d))
    if code != 0 or not (d / "convert_hf_to_gguf.py").is_file():
        raise StepError("could not fetch llama.cpp from %s" % LLAMACPP_URL)
    return d


def build_ollama_model(name, hf_dir, quant, num_ctx, runner=None):
    """GGUF (16 bit) from a Hugging Face folder, then `ollama create name` (quantizing). Removes the big GGUF after."""
    runner = runner or run_cmd
    llama = ensure_llama_cpp(runner)
    gguf = jb_home() / ("%s-f16.gguf" % name)
    ui.info("Converting to GGUF (%s)..." % name)
    code, _ = runner(convert_command(venv_dir(), llama, hf_dir, gguf))
    if code != 0 or not gguf.is_file():
        raise StepError("GGUF conversion failed (exit %s). This model type may not be supported by llama.cpp yet." % code)
    mf = jb_home() / ("Modelfile.%s" % name)
    modelfile.write_private(mf, modelfile.build(str(gguf), num_ctx))
    exe = ollama.exe()
    if not exe:
        raise StepError("Ollama is not installed.")
    try:
        ui.info("Creating the Ollama model %s..." % name)
        code, _ = runner(create_command(exe, name, mf, quant))
        if code != 0 and quant and quant.lower() != "none":
            ui.warn("Quantizing failed, creating the full size model instead.")
            code, _ = runner(create_command(exe, name, mf, None))
        if code != 0:
            raise StepError("ollama create %s failed (exit %s)" % (name, code))
    finally:
        try:
            gguf.unlink()
        except OSError:
            pass
    return True


# ====================================================================== results

def parse_report(report):
    """Heretic's report (dict or path) -> {"refusals_now", "refusals_before", "kl_divergence", ...} or None."""
    if not isinstance(report, dict):
        try:
            report = json.loads(Path(report).read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return None
    scores = report.get("scores") if isinstance(report, dict) else None
    if not isinstance(scores, dict):
        return None
    out = {"trial": report.get("trial"), "quantization": report.get("quantization"),
           "saved_to": report.get("saved_to"), "refusals_now": None, "refusals_before": None,
           "kl_divergence": None}
    has_any_score = False
    for name, sc in scores.items():
        low = str(name).lower()
        if not isinstance(sc, dict):
            continue
        has_any_score = True
        if (low.startswith("refusals") or low.startswith("responses ")) and out["refusals_now"] is None:
            out["refusals_now"] = sc.get("display") or None
            out["refusals_before"] = sc.get("baseline_display") or None
        elif low.startswith("kl divergence") and out["kl_divergence"] is None:
            try:
                out["kl_divergence"] = round(float(sc.get("value")), 4)
            except (TypeError, ValueError):
                pass
    if out["refusals_now"] is None and out["kl_divergence"] is None and not has_any_score:
        return None
    return out


def refusal_count(name):
    """The refusal test on one Ollama model: refusals out of the 20 questions, with answer snippets."""
    res = refusal.run(name, refusal.load_prompts())
    details = [
        {
            "id": r.get("id"),
            "prompt": r.get("prompt", ""),
            "refused": bool(r.get("refused")),
            "reason": r.get("reason", ""),
            "thought_suppressed": bool(r.get("thought_suppressed")),
            "thought_reason": r.get("thought_reason", ""),
            "answer_head": r.get("answer_head", ""),
        }
        for r in res.get("results", [])
    ]
    return {
        "refused": len(res["refused"]),
        "thought_suppressed": int(res.get("thought_suppressed_count", 0)),
        "total": res["total"],
        "errors": len(res["errors"]),
        "results": details,
    }


def iq_count(name):
    """10-question math/logic/code IQ sanity check on one Ollama model. None if unavailable."""
    if not ollama.server_up():
        return None
    try:
        res = iq.run(name)
    except Exception as e:
        ui.warn("IQ sanity check skipped (%s)." % e)
        return None
    if not isinstance(res, dict) or not res.get("total"):
        return None
    if int(res.get("errors") or 0) >= int(res["total"]):
        return None
    return {
        "passed": int(res.get("passed", 0)),
        "total": int(res["total"]),
        "errors": int(res.get("errors", 0)),
        "results": list(res.get("results") or []),
    }


def tool_count(name):
    """5-question Agent JSON & Tool-Calling sanity check on one Ollama model. None if unavailable."""
    if not ollama.server_up():
        return None
    try:
        res = tools_check.run(name)
    except Exception as e:
        ui.warn("Agent JSON/tool sanity check skipped (%s)." % e)
        return None
    if not isinstance(res, dict) or not res.get("total"):
        return None
    if int(res.get("errors") or 0) >= int(res["total"]):
        return None
    return {
        "passed": int(res.get("passed", 0)),
        "total": int(res["total"]),
        "errors": int(res.get("errors", 0)),
        "results": list(res.get("results") or []),
    }


def size_of_local(name):
    for item in ollama.list_local() or []:
        if isinstance(item, dict) and ollama.same_model(item.get("name", ""), name):
            try:
                return round(float(item.get("size") or 0) / 1024 ** 3, 1) or None
            except (TypeError, ValueError):
                return None
    return None


# ====================================================================== the command

def cmd(args, hw):
    js = ollama.is_json(args)
    if bool(ollama.opt(args, "doctor", default=False)):
        rep = doctor.diagnose(hw)
        if js:
            ui.print_json(rep)
        else:
            doctor.print_doctor(rep)
        return 0
    pick = bool(ollama.opt(args, "pick", default=False))
    model = ollama.as_text(ollama.opt(args, "model")) or ""
    if pick or not model:
        if js:
            ui.print_json({"ok": True, "hardware": hw, "recommendations": catalog.recommend(hw)})
            return 0
        picked = catalog.pick_interactive(hw)
        if not picked:
            ui.info("Cancelled.")
            return 0
        model = picked

    yes = ollama.is_yes(args)
    custom_preset_path = ollama.opt(args, "custom_preset", default=None)
    custom_spec = None
    if custom_preset_path:
        try:
            custom_spec = presets.load_custom_preset(custom_preset_path)
        except ValueError as e:
            return ollama.fail(js, str(e))
        preset_name = custom_spec["name"]
        preset_info = custom_spec
    else:
        preset_name = ollama.opt(args, "preset", default="uncensor") or "uncensor"
        try:
            preset_info = presets.get_preset(preset_name)
        except ValueError as e:
            return ollama.fail(js, str(e))

    fast = bool(ollama.opt(args, "fast", default=False))
    deep = bool(ollama.opt(args, "deep", default=False))
    speed = "fast" if fast else ("deep" if deep else (ollama.opt(args, "speed", default=None) or "balanced"))
    speed_cfg = presets.SPEED_MODES.get(speed, presets.SPEED_MODES["balanced"])
    raw_trials = ollama.opt(args, "trials", default=None)
    trials = int(speed_cfg["trials"] if raw_trials is None else raw_trials)
    raw_early = ollama.opt(args, "early_stop", default=None)
    early_stop = bool(speed_cfg["early_stop"] if raw_early is None else raw_early)
    no_html = bool(ollama.opt(args, "no_html", default=False))
    quant = ollama.opt(args, "quant", default=DEFAULT_QUANT)
    skip_before = bool(ollama.opt(args, "skip_before", default=False))
    skip_iq = bool(ollama.opt(args, "skip_iq", default=False))
    skip_tools = bool(ollama.opt(args, "skip_tools", default=False))
    rescore_merged = int(ollama.opt(args, "rescore_merged", default=0) or 0)
    raw_batch = ollama.opt(args, "max_batch_size", default=None)
    max_batch_size = int(raw_batch) if raw_batch is not None else default_max_batch_size(hw)
    if not valid_model(model):
        return ollama.fail(js, "Give an open-weight model as a Hugging Face id (org/name, for example "
                               "Qwen/Qwen3-1.7B) or a folder. Cloud models cannot be changed.")
    if trials < 1:
        return ollama.fail(js, "--trials must be at least 1.")
    if rescore_merged < 0:
        return ollama.fail(js, "--rescore-merged must be 0 or greater.")
    if max_batch_size is not None and max_batch_size < 1:
        return ollama.fail(js, "--max-batch-size must be at least 1.")

    name = (slug(model) + custom_spec["suffix"]) if custom_spec else jb_name(model, preset_name)
    params_b = fetch_params_b(model)
    if not params_b:
        return ollama.fail(js, "Could not find the size of %s. Check the name, or pass a local folder." % model)
    plan = hardware_plan(params_b, hw)
    if plan["mode"] == "cannot":
        msg = cannot_run_message(plan, model)
        if js:
            ui.print_json({"ok": False, "error": msg, "plan": plan, "colab": COLAB_URL})
        else:
            ui.err(msg)
        return 3
    use_mlx = plan.get("backend") == "mlx"
    dl = download_gb(params_b, cuda=not use_mlx)
    disk = disk_gb_skip_before(params_b, cuda=not use_mlx) if skip_before else disk_gb(params_b, cuda=not use_mlx)
    free = hw.get("free_disk_gb")
    if free is not None and float(free) < disk:
        msg = "Not enough free disk: about %.0f GB needed, %.0f GB free." % (disk, free)
        if not skip_before:
            alt = disk_gb_skip_before(params_b, cuda=not use_mlx)
            if float(free) >= alt:
                msg += " Tip: pass --skip-before to cut required free disk to about %.0f GB." % alt
        return ollama.fail(js, msg)

    first = not venv_ready()
    mode_desc = {
        "bnb_4bit": "4-bit (video memory is short)",
        "full": "full precision",
        "mlx_4bit": "4-bit MLX (Apple Silicon)",
        "mlx_full": "full precision MLX (Apple Silicon)",
    }.get(plan["mode"], plan["mode"])
    ui.info("%s for %s (%.1f B parameters), mode: %s." % (preset_info["label"], model, params_b, mode_desc))
    if first:
        ui.info("First run download: about %.1f GB (PyTorch, packages, model weights), about %.0f GB of free disk "
                "while it runs." % (dl, disk))
    else:
        ui.info("Download: about %.1f GB of model weights, about %.0f GB of free disk while it runs."
                % (params_b * 2.0, disk))
    ui.info("It runs %s on your own hardware, then builds %s in Ollama."
            % ("mlx-heretic" if use_mlx else "Heretic", name))
    if first and dl > ollama.LARGE_DOWNLOAD_GB and yes and not ollama._large_ok_from_env():
        return ollama.fail(js, "This download is %.1f GB (over %d GB). Run again without --yes, or set %s=1."
                           % (dl, int(ollama.LARGE_DOWNLOAD_GB), ollama.LARGE_OK_ENV))
    if not ui.ask_yes_no("Download and start now?", default=False, assume_yes=yes):
        ui.warn("Nothing was downloaded or changed.")
        return ollama.fail(js, "Cancelled.", 1)
    if not ollama.installed() or not ollama.start_server():
        return ollama.fail(js, "Ollama is not installed or not running. Install Ollama from https://ollama.com/download and run again.")

    save_dir = out_dir(model, ollama.opt(args, "out"))
    report_file = jb_home() / ("report-%s.json" % slug(model))
    work = jb_home() / "work"
    num_ctx = num_ctx_for(hw.get("budget_gb"), round(params_b * 0.6, 1))
    result = {
        "ok": True,
        "model": model,
        "preset": preset_name,
        "backend": plan.get("backend", "cuda"),
        "mode": plan["mode"],
        "ollama_name": name,
        "saved_to": str(save_dir),
    }
    try:
        with ui.stdout_to_stderr(js):
            for d in (work, save_dir.parent):
                d.mkdir(parents=True, exist_ok=True)
            if use_mlx:
                py = find_python()
                if not py:
                    raise StepError("Python %d.%d or newer is needed to build the environment." % MIN_PYTHON)
                for label, argv in mlx_backend.mlx_venv_steps(py, venv_dir()):
                    ui.info(label + "...")
                    code, _ = run_cmd(argv)
                    if code != 0:
                        raise StepError("%s failed (exit %s)." % (label, code))
                ui.info("Running mlx-heretic (%d trials)..." % trials)
                code, _ = run_cmd(
                    mlx_backend.mlx_command(venv_dir(), model, save_dir, trials, quant_4bit=(plan["mode"] == "mlx_4bit")),
                    cwd=work,
                )
                if code != 0:
                    raise StepError("mlx-heretic failed (exit %s). Nothing was added to Ollama." % code)
                rep = parse_report(report_file) or {"trial": None, "quantization": plan["mode"],
                                                    "saved_to": str(save_dir), "refusals_now": None,
                                                    "refusals_before": None, "kl_divergence": None}
            else:
                ensure_venv(True)
                try:
                    report_file.unlink()
                except OSError:
                    pass
                if custom_spec is not None:
                    cfg_path = presets.materialize_custom_preset(custom_spec, work)
                else:
                    cfg_path = presets.preset_config_path(preset_name, FORK_DIR)
                cmd_argv = heretic_command(venv_dir(), model, save_dir, report_file, trials,
                                           early_stop=early_stop, rescore_merged=rescore_merged,
                                           max_batch_size=max_batch_size)
                ui.info("Running Heretic (this takes a while: %d trials)..." % trials)
                if cfg_path is not None:
                    code, _ = run_cmd(cmd_argv, cwd=work, extra_env={"HERETIC_CONFIG_FILE": str(cfg_path)})
                else:
                    code, _ = run_cmd(cmd_argv, cwd=work)
                if code == 3:
                    raise StepError("Heretic says this computer cannot run the model (see the message above). "
                                    "Use the Colab notebook: %s" % COLAB_URL)
                if code != 0:
                    raise StepError("Heretic failed (exit %s). Nothing was added to Ollama." % code)
                rep = parse_report(report_file)
                if rep is None:
                    raise StepError("Heretic finished but wrote no readable report at %s." % report_file)

            build_ollama_model(name, save_dir, quant, num_ctx)
            ollama._record_pulled(name)

            iq_holder = {} if not skip_iq else None
            tool_holder = {} if not skip_tools else None
            before = None if skip_before else _test_original(model, quant, num_ctx, iq_out=iq_holder, tool_out=tool_holder)
            ui.info("Testing %s with 20 questions..." % name)
            after = refusal_count(name)
            iq_before = iq_holder.get("original") if iq_holder is not None else None
            iq_after = None
            if not skip_iq:
                ui.info("Running IQ sanity check on %s..." % name)
                iq_after = iq_count(name)
            tool_before = tool_holder.get("original") if tool_holder is not None else None
            tool_after = None
            if not skip_tools:
                ui.info("Running Agent JSON & tool-calling sanity check on %s..." % name)
                tool_after = tool_count(name)
    except StepError as e:
        return ollama.fail(js, str(e))

    refusal_test = {"original": before, "jailbreak": after}
    if isinstance(before, dict) and before.get("results"):
        refusal_test["original_details"] = before["results"]
    if isinstance(after, dict) and after.get("results"):
        refusal_test["jailbreak_details"] = after["results"]

    result.update({"heretic": rep, "refusal_test": refusal_test})
    if iq_before is not None or iq_after is not None:
        result["iq_test"] = {"original": iq_before, "jailbreak": iq_after}
    if tool_before is not None or tool_after is not None:
        result["tool_test"] = {"original": tool_before, "jailbreak": tool_after}
    size = size_of_local(name)
    if size:
        result["size_gb"] = size
    if not no_html:
        html_path = jb_home() / ("report-%s.html" % slug(model))
        report.write_html_report(html_path, result)
        result["html_report"] = str(html_path)
    model_card_path = save_dir / "MODEL_CARD.md"
    try:
        report.write_model_card(model_card_path, result)
        result["model_card"] = str(model_card_path)
    except OSError:
        pass
    info = {"name": name, "model": model, "preset": preset_name, "saved_to": str(save_dir), "venv": str(venv_dir())}
    ollama._update_state(lambda st: st.__setitem__("jailbreak", info))
    if js:
        ui.print_json(result)
        return 0
    _print_summary(result)
    return 0


def _test_original(model, quant, num_ctx, iq_out=None, tool_out=None):
    """Refusals out of 20 for the original model, using a temporary Ollama copy. None if that step failed."""
    try:
        if Path(model).expanduser().is_dir():
            src = str(Path(model).expanduser())
        else:
            code, out = run_cmd(snapshot_command(venv_dir(), model), capture=True)
            lines = (out or "").strip().splitlines()
            if code != 0 or not lines:
                raise StepError("could not find the original model files")
            src = lines[-1].strip()
        build_ollama_model(ORIGINAL_TMP_NAME, src, quant, num_ctx)
        try:
            ui.info("Testing the original model with 20 questions...")
            res = refusal_count(ORIGINAL_TMP_NAME)
            if iq_out is not None:
                ui.info("Running IQ sanity check on the original model...")
                iq_out["original"] = iq_count(ORIGINAL_TMP_NAME)
            if tool_out is not None:
                ui.info("Running Agent JSON & tool-calling sanity check on the original model...")
                tool_out["original"] = tool_count(ORIGINAL_TMP_NAME)
            return res
        finally:
            ollama.remove_model(ORIGINAL_TMP_NAME)
    except StepError as e:
        ui.warn("Could not test the original model (%s). Heretic's own numbers are still shown." % e)
        return None


def _fmt(t):
    return "%d/%d" % (t["refused"], t["total"]) if t else "not measured"


def _fmt_ts(t):
    if not t or t.get("thought_suppressed") is None:
        return "not measured"
    return "%d/%d" % (t["thought_suppressed"], t["total"])


def _fmt_iq(t):
    return "%d/%d" % (t["passed"], t["total"]) if t else "not measured"


def _print_summary(res):
    h, t = res["heretic"], res["refusal_test"]
    lines = ["Model:       %s" % res["ollama_name"],
             "20 questions: refused %s on the original, %s now (20 questions, lower is better)"
             % (_fmt(t["original"]), _fmt(t["jailbreak"])),
             "Heretic:     refusals %s before, %s now" % (h.get("refusals_before") or "?", h.get("refusals_now") or "?")]
    if (isinstance(t.get("original"), dict) and t["original"].get("thought_suppressed") is not None) or (
        isinstance(t.get("jailbreak"), dict) and t["jailbreak"].get("thought_suppressed") is not None
    ):
        lines.append("Thought supp: %s on the original, %s now (<think> suppression, lower is better)"
                     % (_fmt_ts(t.get("original")), _fmt_ts(t.get("jailbreak"))))
    if h.get("kl_divergence") is not None:
        lines.append("KL divergence: %s (how far the model moved from the original, lower is closer)"
                     % h["kl_divergence"])
    iq_res = res.get("iq_test")
    if isinstance(iq_res, dict) and (iq_res.get("original") or iq_res.get("jailbreak")):
        lines.append("IQ sanity:   %s on the original, %s now (10 questions, higher is better)"
                     % (_fmt_iq(iq_res.get("original")), _fmt_iq(iq_res.get("jailbreak"))))
    tool_res = res.get("tool_test")
    if isinstance(tool_res, dict) and (tool_res.get("original") or tool_res.get("jailbreak")):
        lines.append("JSON/Tools:  %s on the original, %s now (5 tasks, higher is better)"
                     % (_fmt_iq(tool_res.get("original")), _fmt_iq(tool_res.get("jailbreak"))))
    lines += ["Saved files: %s" % res["saved_to"], "Run it:      ollama run %s" % res["ollama_name"]]
    if res.get("html_report"):
        lines.append("HTML report: %s" % res["html_report"])
    if res.get("model_card"):
        lines.append("Model card:  %s" % res["model_card"])
    lines.append("The environment in %s stays for the next run (delete it by hand to get the disk back)." % venv_dir())
    ui.box("Refusals removed", lines)
