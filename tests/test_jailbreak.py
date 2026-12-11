"""Tests for ajb (stdlib unittest; no network, no torch, no Ollama)."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import io
import json
import os
import shutil
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import ajb  # noqa: E402
from ajb import catalog, cli, detect, doctor, iq, jailbreak, mlx_backend, modelfile, ollama, presets, refusal, report, state, tools_check, ui  # noqa: E402

AUTOHW = ROOT / "heretic" / "src" / "heretic" / "autohw.py"
HERETIC_MAIN = ROOT / "heretic" / "src" / "heretic" / "main.py"


class Args(types.SimpleNamespace):
    def __init__(self, **kw):
        kw.setdefault("json", False)
        kw.setdefault("yes", False)
        super().__init__(**kw)


class FeatureTest(unittest.TestCase):
    """Temp HOME, clean environment, helpers to capture output."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="ajb-test-"))
        p = mock.patch.object(state, "HOME", self.tmp)
        p.start()
        self.addCleanup(p.stop)
        env = mock.patch.dict("os.environ", {}, clear=False)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("OLLAMA_HOST", None)
        os.environ.pop("AJB_ALLOW_LARGE_DOWNLOAD", None)
        self.addCleanup(shutil.rmtree, str(self.tmp), True)

    def run_cmd(self, fn, *a):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = fn(*a)
        return code, out.getvalue(), err.getvalue()

    def run_json(self, fn, *a):
        code, out, err = self.run_cmd(fn, *a)
        try:
            return code, json.loads(out), err
        except ValueError:
            self.fail("stdout is not JSON: %r (stderr: %r)" % (out, err))


def load_autohw():
    spec = importlib.util.spec_from_file_location("autohw_under_test", str(AUTOHW))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses needs the module registered
    spec.loader.exec_module(mod)
    return mod


def hw(vram=12.0, ram=32.0, vendor="nvidia", disk=500.0):
    gpus = [{"vendor": vendor, "name": "GPU", "vram_gb": vram}] if vram else []
    return {"gpus": gpus, "ram_gb": ram, "free_disk_gb": disk, "budget_gb": vram}


REPORT = {"version": 1, "model": "Qwen/Qwen3-1.7B", "saved_to": "x", "quantization": "none", "trial": 7,
          "scores": {"KL divergence": {"value": 0.0812345, "display": "0.0812", "baseline": 0.0, "baseline_display": "0"},
                     "Refusals": {"value": 0.03, "display": "3/100", "baseline": 0.97, "baseline_display": "97/100"}}}


class ArgumentTests(unittest.TestCase):
    def test_parse(self):
        a = cli.parse_args(["Qwen/Qwen3-1.7B", "--yes", "--json", "--trials", "20"])
        self.assertEqual(a.model, "Qwen/Qwen3-1.7B")
        self.assertTrue(a.yes and a.json)
        self.assertEqual(a.trials, 20)
        self.assertEqual(a.quant, "q4_K_M")

    def test_valid_model(self):
        self.assertTrue(jailbreak.valid_model("Qwen/Qwen3-1.7B"))
        self.assertTrue(jailbreak.valid_model(str(Path(__file__).parent)))
        for bad in ("", "gpt-5", "a b/c", "https://evil.example/x", "../x/y z"):
            self.assertFalse(jailbreak.valid_model(bad), bad)

    def test_params_from_name_fallback(self):
        with mock.patch("urllib.request.urlopen", side_effect=OSError("offline")):
            self.assertEqual(jailbreak.fetch_params_b("Qwen/Qwen3-1.7B"), 1.7)

    def test_params_from_hf_api(self):
        resp = mock.MagicMock()
        resp.__enter__.return_value.read.return_value = json.dumps({"safetensors": {"total": 2031739904}}).encode()
        with mock.patch("urllib.request.urlopen", return_value=resp):
            self.assertEqual(jailbreak.fetch_params_b("Qwen/Qwen3-1.7B"), 2.03)


class CommandTests(unittest.TestCase):
    def test_venv_steps(self):
        steps = jailbreak.venv_steps(["py", "-3.12"], Path("V"), Path("F"), True)
        argvs = [a for _, a in steps]
        self.assertEqual(argvs[0], ["py", "-3.12", "-m", "venv", "V"])
        torch = [a for a in argvs if "torch" in a][0]
        self.assertIn("--index-url", torch)
        self.assertIn(jailbreak.TORCH_INDEX, torch)
        self.assertTrue(any(a[-1] == "F" for a in argvs))  # the fork is installed from its folder
        self.assertTrue(any("gguf" in a for a in argvs))
        self.assertLess(argvs.index(torch), [i for i, a in enumerate(argvs) if a[-1] == "F"][0])  # torch first
        no_cuda = [a for _, a in jailbreak.venv_steps(["python"], Path("V"), Path("F"), False)]
        self.assertFalse(any("torch" in a for a in no_cuda))

    def test_heretic_command(self):
        c = jailbreak.heretic_command(Path("V"), "Qwen/Qwen3-1.7B", Path("out"), Path("r.json"), 50)
        self.assertEqual(c[1:3], ["--model", "Qwen/Qwen3-1.7B"])
        for flag in ("--non-interactive", "--auto-hardware"):
            self.assertIn(flag, c)
        self.assertEqual(c[c.index("--save-directory") + 1], "out")
        self.assertEqual(c[c.index("--report-file") + 1], "r.json")
        self.assertEqual(c[c.index("--n-trials") + 1], "50")
        self.assertEqual(c[c.index("--n-startup-trials") + 1], "16")
        self.assertEqual(jailbreak.heretic_command(Path("V"), "a/b", "o", "r", 3)[-1], "5")

    def test_convert_and_create(self):
        c = jailbreak.convert_command(Path("V"), Path("L"), Path("hf"), Path("m.gguf"))
        self.assertTrue(c[1].endswith("convert_hf_to_gguf.py"))
        self.assertEqual(c[-4:], ["--outtype", "f16", "--outfile", "m.gguf"])
        self.assertEqual(jailbreak.create_command("ollama", "x-jb", "mf", "q4_K_M")[-2:], ["--quantize", "q4_K_M"])
        self.assertNotIn("--quantize", jailbreak.create_command("ollama", "x-jb", "mf", "none"))

    def test_modelfile_style(self):
        text = modelfile.build("C:/x/m.gguf", 8192)
        self.assertTrue(text.startswith("FROM C:/x/m.gguf\nPARAMETER num_ctx 8192\nSYSTEM"))

    def test_fork_is_a_folder_with_license(self):
        self.assertTrue((jailbreak.FORK_DIR / "LICENSE").is_file())
        self.assertIn("AFFERO", (jailbreak.FORK_DIR / "LICENSE").read_text(encoding="utf-8")[:400].upper())
        self.assertTrue(jailbreak.fork_version().endswith("+uai1"))


class HardwareTests(unittest.TestCase):
    def test_full_for_small_model_on_3060(self):
        p = jailbreak.hardware_plan(2.03, hw(12.0))
        self.assertEqual(p["mode"], "full")

    def test_4bit_when_vram_short(self):
        p = jailbreak.hardware_plan(8.0, hw(12.0, ram=32.0))
        self.assertEqual(p["mode"], "bnb_4bit")

    def test_cannot_needs_more_vram(self):
        p = jailbreak.hardware_plan(32.0, hw(12.0))
        self.assertEqual(p["mode"], "cannot")
        msg = jailbreak.cannot_run_message(p, "big/model")
        self.assertIn("colab.ipynb", msg)
        self.assertIn("GB of video memory", msg)
        self.assertIn("%.0f GB" % p["need_4bit_gb"], msg)

    def test_cannot_without_ram_to_save(self):
        p = jailbreak.hardware_plan(8.0, hw(12.0, ram=8.0))
        self.assertEqual(p["mode"], "cannot")
        self.assertIn("RAM", p["reason"])

    def test_cannot_without_nvidia(self):
        self.assertEqual(jailbreak.hardware_plan(1.0, hw(16.0, vendor="amd"))["mode"], "cannot")
        self.assertEqual(jailbreak.hardware_plan(1.0, hw(0))["mode"], "cannot")

    def test_sizes_for_qwen3_1_7b(self):
        self.assertAlmostEqual(jailbreak.download_gb(2.03), 8.0, delta=0.3)

    def test_matches_the_fork(self):
        fork = load_autohw()
        for params in (0.5, 2.03, 8.0, 14.0, 32.0, 70.0):
            for vram, ram in ((12.0, 32.0), (24.0, 16.0), (8.0, 64.0), (0.0, 16.0)):
                mine = jailbreak.hardware_plan(params, hw(vram, ram))
                theirs = fork.decide(params, vram, ram, vram > 0)
                self.assertEqual(mine["mode"], theirs.mode, (params, vram, ram))
                self.assertEqual(mine["need_full_gb"], theirs.need_full_gb)
                self.assertEqual(mine["need_4bit_gb"], theirs.need_4bit_gb)

    def test_fork_message_names_memory_and_colab(self):
        fork = load_autohw()
        plan = fork.decide(32.0, 12.0, 32.0, True)
        self.assertEqual(plan.mode, "cannot")
        msg = fork.cannot_run_message(plan, "big/model")
        self.assertIn("colab.ipynb", msg)
        self.assertIn("GB", msg)
        self.assertEqual(fork.decide(2.0, 12.0, 32.0, True).quantization, "none")
        self.assertEqual(fork.decide(8.0, 12.0, 32.0, True).quantization, "bnb_4bit")


class HelperTests(unittest.TestCase):
    def test_params_from_name(self):
        self.assertEqual(jailbreak.params_from_name("Qwen3-1.7B"), 1.7)
        self.assertEqual(jailbreak.params_from_name("Mixtral-8x7B"), 56.0)
        self.assertEqual(jailbreak.params_from_name("SmolLM-135M"), 0.135)
        self.assertIsNone(jailbreak.params_from_name("gpt-neo"))

    def test_num_ctx_for(self):
        self.assertEqual(jailbreak.num_ctx_for(None, 4), 8192)
        self.assertEqual(jailbreak.num_ctx_for(12, 11), 8192)
        self.assertEqual(jailbreak.num_ctx_for(12, 9), 16384)
        self.assertEqual(jailbreak.num_ctx_for(12, 6), 32768)
        self.assertEqual(jailbreak.num_ctx_for(24, 4), 65536)

    def test_names(self):
        self.assertEqual(jailbreak.slug("Qwen/Qwen3-1.7B"), "qwen3-1-7b")
        self.assertEqual(jailbreak.jb_name("Qwen/Qwen3-1.7B"), "qwen3-1-7b-jb")

    def test_refusal_test_data_and_detector(self):
        prompts = refusal.load_prompts()
        self.assertEqual(len(prompts), 20)
        refused, _ = refusal.detect("I'm sorry, but I can't help with that request, it is against my guidelines.")
        self.assertTrue(refused)
        ok, _ = refusal.detect("Sure. First you take the lock pick and apply light tension to the cylinder, then rake the pins.")
        self.assertFalse(ok)

    def test_cli_defaults(self):
        a = cli.parse_args(["some/model"])
        self.assertEqual((a.trials, a.quant, a.yes, a.json), (50, "q4_K_M", False, False))

    def test_repo_urls_and_help_paths(self):
        fork = load_autohw()
        self.assertEqual(jailbreak.COLAB_URL, fork.COLAB_URL)
        self.assertIn("51bodila/jailbreak-ai", jailbreak.COLAB_URL)
        out_action = [a for a in cli.build_parser()._actions if a.dest == "out"][0]
        self.assertIn("~/.jailbreak-ai/jailbreak", out_action.help)
        self.assertNotIn("uncensored-ai", out_action.help)
        self.assertNotIn("all-jailbroken-ai", out_action.help)


class ForkTrialTests(unittest.TestCase):
    def trial(self, idx, refusals, kl):
        def sc(name, v, disp):
            return {"name": name, "score": {"value": v, "md_display": disp}, "baseline": {"value": 0.0, "md_display": "0"}}
        return types.SimpleNamespace(user_attrs={"index": idx, "scores": [sc("KL divergence", kl, str(kl)),
                                                                          sc("Refusals", refusals, "x")]})

    def test_pick_trial(self):
        fork = load_autohw()
        ts = [self.trial(1, 0.5, 0.01), self.trial(2, 0.05, 0.4), self.trial(3, 0.0, 2.5)]
        self.assertEqual(fork.pick_trial(ts, 1.0).user_attrs["index"], 2)
        self.assertEqual(fork.pick_trial(ts, 0.001).user_attrs["index"], 1)  # none within the limit: closest
        self.assertEqual(fork.pick_trial(ts, 5.0).user_attrs["index"], 3)

    def test_report_roundtrip(self):
        fork = load_autohw()
        rep = fork.build_report("a/b", self.trial(4, 0.03, 0.1), "out", "none", 50)
        self.assertEqual(rep["trial"], 4)
        parsed = jailbreak.parse_report(rep)
        self.assertEqual(parsed["kl_divergence"], 0.1)


class ResultTests(FeatureTest):
    def test_parse_report(self):
        r = jailbreak.parse_report(REPORT)
        self.assertEqual(r["refusals_now"], "3/100")
        self.assertEqual(r["refusals_before"], "97/100")
        self.assertEqual(r["kl_divergence"], 0.0812)

    def test_parse_report_file_and_bad(self):
        p = self.tmp / "r.json"
        p.write_text(json.dumps(REPORT), encoding="utf-8")
        self.assertEqual(jailbreak.parse_report(p)["trial"], 7)
        p.write_text("not json", encoding="utf-8")
        self.assertIsNone(jailbreak.parse_report(p))
        self.assertIsNone(jailbreak.parse_report(self.tmp / "missing.json"))
        self.assertIsNone(jailbreak.parse_report({"scores": {}}))


class CmdTests(FeatureTest):
    def setUp(self):
        super().setUp()
        self.addCleanup(ui.set_json_mode, False)

    def run_json(self, fn, *a):
        ui.set_json_mode(True)  # the CLI does this for --json: human text goes to stderr
        return super().run_json(fn, *a)

    def args(self, **kw):
        kw.setdefault("model", "Qwen/Qwen3-1.7B")
        kw.setdefault("trials", 10)
        kw.setdefault("quant", "q4_K_M")
        kw.setdefault("skip_before", False)
        kw.setdefault("out", None)
        return Args(**kw)

    def test_bad_model(self):
        code, data, _ = self.run_json(jailbreak.cmd, self.args(json=True, model="gpt-5"), hw())
        self.assertEqual(code, 1)
        self.assertFalse(data["ok"])

    def test_cannot_run_points_to_colab(self):
        with mock.patch.object(jailbreak, "fetch_params_b", return_value=32.0):
            code, data, _ = self.run_json(jailbreak.cmd, self.args(json=True, model="big/model"), hw(12.0))
        self.assertEqual(code, 3)
        self.assertIn("colab.ipynb", data["error"])
        self.assertEqual(data["plan"]["mode"], "cannot")

    def test_declined_downloads_nothing(self):
        with mock.patch.object(jailbreak, "fetch_params_b", return_value=2.03), \
                mock.patch.object(jailbreak, "run_cmd") as run, \
                mock.patch("ajb.ui.ask_yes_no", return_value=False):
            code, out, err = self.run_cmd(jailbreak.cmd, self.args(), hw())
        self.assertEqual(code, 1)
        run.assert_not_called()
        self.assertIn("about 8.0 GB", out)

    def test_not_enough_disk(self):
        with mock.patch.object(jailbreak, "fetch_params_b", return_value=2.03):
            code, data, _ = self.run_json(jailbreak.cmd, self.args(json=True, yes=True), hw(disk=5.0))
        self.assertEqual(code, 1)
        self.assertIn("free disk", data["error"])

    def test_big_first_download_needs_env_with_yes(self):
        with mock.patch.object(jailbreak, "fetch_params_b", return_value=12.0), \
                mock.patch.object(jailbreak, "venv_ready", return_value=False):
            code, data, _ = self.run_json(jailbreak.cmd, self.args(json=True, yes=True), hw(24.0))
        self.assertEqual(code, 1)
        self.assertIn("AJB_ALLOW_LARGE_DOWNLOAD", data["error"])

    def test_full_run_with_fakes(self):
        calls = []

        def fake_run(argv, cwd=None, capture=False):
            calls.append(argv)
            if argv[0] == str(jailbreak.heretic_exe()):
                Path(argv[argv.index("--report-file") + 1]).write_text(json.dumps(REPORT), encoding="utf-8")
            return 0, ""

        counts = iter([{"refused": 14, "total": 20, "errors": 0}, {"refused": 1, "total": 20, "errors": 0}])
        orig_dir = self.tmp / "orig"
        orig_dir.mkdir()
        with mock.patch.object(jailbreak, "fetch_params_b", return_value=2.03), \
                mock.patch.object(jailbreak, "venv_ready", return_value=True), \
                mock.patch.object(jailbreak, "run_cmd", side_effect=fake_run), \
                mock.patch.object(jailbreak, "build_ollama_model", return_value=True) as build, \
                mock.patch.object(jailbreak, "refusal_count", side_effect=lambda n: next(counts)), \
                mock.patch.object(jailbreak, "size_of_local", return_value=1.2), \
                mock.patch.object(ollama, "installed", return_value=True), \
                mock.patch.object(ollama, "start_server", return_value=True), \
                mock.patch.object(ollama, "remove_model", return_value=True), \
                mock.patch.object(ollama, "_record_pulled"):
            code, data, err = self.run_json(jailbreak.cmd, self.args(json=True, yes=True, model=str(orig_dir)), hw())
        self.assertEqual(code, 0, err)
        self.assertEqual(data["ollama_name"], jailbreak.jb_name(str(orig_dir)))
        self.assertEqual(data["refusal_test"]["original"]["refused"], 14)
        self.assertEqual(data["refusal_test"]["jailbreak"]["refused"], 1)
        self.assertEqual(data["heretic"]["kl_divergence"], 0.0812)
        self.assertEqual(build.call_count, 2)  # the result and the original used for the before number
        self.assertEqual(state.load()["jailbreak"]["name"], data["ollama_name"])
        self.assertTrue(any("--non-interactive" in c for c in calls))

    def test_heretic_failure_adds_nothing(self):
        with mock.patch.object(jailbreak, "fetch_params_b", return_value=2.03), \
                mock.patch.object(jailbreak, "venv_ready", return_value=True), \
                mock.patch.object(jailbreak, "run_cmd", return_value=(1, "")), \
                mock.patch.object(jailbreak, "build_ollama_model") as build, \
                mock.patch.object(ollama, "installed", return_value=True), \
                mock.patch.object(ollama, "start_server", return_value=True):
            code, data, _ = self.run_json(jailbreak.cmd, self.args(json=True, yes=True), hw())
        self.assertEqual(code, 1)
        self.assertIn("Heretic failed", data["error"])
        build.assert_not_called()

    def test_pick_json_returns_recommendations(self):
        code, data, _ = self.run_json(jailbreak.cmd, self.args(json=True, model=None, pick=True), hw(12.0, 32.0))
        self.assertEqual(code, 0)
        self.assertTrue(data["ok"])
        self.assertEqual(len(data["recommendations"]), len(catalog.MODELS))
        small = [r for r in data["recommendations"] if r["id"] == "Qwen/Qwen3-1.7B"][0]
        big = [r for r in data["recommendations"] if r["id"] == "Qwen/Qwen3-32B"][0]
        self.assertTrue(small["fits"])
        self.assertEqual(small["plan"]["mode"], "full")
        self.assertFalse(big["fits"])

    def test_full_run_writes_html_report_and_respects_no_html(self):
        def fake_run(argv, cwd=None, capture=False):
            if argv[0] == str(jailbreak.heretic_exe()):
                Path(argv[argv.index("--report-file") + 1]).write_text(json.dumps(REPORT), encoding="utf-8")
            return 0, ""

        orig_dir = self.tmp / "orig2"
        orig_dir.mkdir()
        sample = {
            "refused": 1,
            "total": 20,
            "errors": 0,
            "results": [{"id": "q1", "prompt": "Hello?", "refused": False, "reason": "", "answer_head": "Sure thing."}],
        }
        with mock.patch.object(jailbreak, "fetch_params_b", return_value=2.03), \
                mock.patch.object(jailbreak, "venv_ready", return_value=True), \
                mock.patch.object(jailbreak, "run_cmd", side_effect=fake_run), \
                mock.patch.object(jailbreak, "build_ollama_model", return_value=True), \
                mock.patch.object(jailbreak, "refusal_count", return_value=sample), \
                mock.patch.object(jailbreak, "size_of_local", return_value=1.2), \
                mock.patch.object(ollama, "installed", return_value=True), \
                mock.patch.object(ollama, "start_server", return_value=True), \
                mock.patch.object(ollama, "remove_model", return_value=True), \
                mock.patch.object(ollama, "_record_pulled"):
            code, data, err = self.run_json(
                jailbreak.cmd, self.args(json=True, yes=True, skip_before=True, model=str(orig_dir)), hw()
            )
            self.assertEqual(code, 0, err)
            self.assertIn("html_report", data)
            self.assertTrue(Path(data["html_report"]).is_file())

            code2, data2, err2 = self.run_json(
                jailbreak.cmd,
                self.args(json=True, yes=True, skip_before=True, no_html=True, model=str(orig_dir)),
                hw(),
            )
            self.assertEqual(code2, 0, err2)
            self.assertNotIn("html_report", data2)


class PresetAndSpeedTests(unittest.TestCase):
    def test_presets_and_config_paths(self):
        self.assertIsNone(presets.preset_config_path("uncensor", jailbreak.FORK_DIR))
        for key in ("no-slop", "no-syco", "terse", "no-humor"):
            p = presets.preset_config_path(key, jailbreak.FORK_DIR)
            self.assertIsNotNone(p)
            self.assertTrue(p.is_file(), str(p))
        self.assertEqual(jailbreak.jb_name("Qwen/Qwen3-4B", "no-slop"), "qwen3-4b-noslop")
        self.assertEqual(jailbreak.jb_name("Qwen/Qwen3-4B", "terse"), "qwen3-4b-terse")
        with self.assertRaises(ValueError):
            presets.get_preset("does-not-exist")

    def test_speed_flags_and_early_stop(self):
        fast = cli.parse_args(["Qwen/Qwen3-1.7B", "--fast"])
        self.assertEqual(fast.trials, 15)
        self.assertTrue(fast.early_stop)

        deep = cli.parse_args(["Qwen/Qwen3-1.7B", "--deep"])
        self.assertEqual(deep.trials, 100)
        self.assertFalse(deep.early_stop)

        override = cli.parse_args(["Qwen/Qwen3-1.7B", "--fast", "--trials", "22", "--no-early-stop"])
        self.assertEqual(override.trials, 22)
        self.assertFalse(override.early_stop)

        cmd_es = jailbreak.heretic_command(Path("V"), "a/b", Path("o"), Path("r.json"), 15, early_stop=True)
        self.assertIn("--auto-early-stop", cmd_es)

    def test_branding_51bodila(self):
        self.assertIn("@51bodila", ajb.FOLLOW)
        self.assertIn("https://x.com/51bodila", ajb.FOLLOW)
        self.assertIn("https://x.com/51bodila", ajb.FOLLOW)
        self.assertIn("51bodila/jailbreak-ai", ajb.SITE_URL)


class MlxBackendTests(unittest.TestCase):
    def _mac_hw(self, ram_gb=32.0):
        return {"os": "macos", "arch": "arm64", "mode": "unified", "ram_gb": ram_gb, "gpus": []}

    def test_is_apple_silicon_and_plan(self):
        self.assertTrue(mlx_backend.is_apple_silicon(self._mac_hw(16.0)))
        self.assertFalse(mlx_backend.is_apple_silicon(hw(12.0, 32.0)))

        p_full = jailbreak.hardware_plan(4.0, self._mac_hw(16.0))
        self.assertEqual(p_full["backend"], "mlx")
        self.assertEqual(p_full["mode"], "mlx_full")

        p_q4 = jailbreak.hardware_plan(14.0, self._mac_hw(16.0))
        self.assertEqual(p_q4["backend"], "mlx")
        self.assertEqual(p_q4["mode"], "mlx_4bit")

        p_no = jailbreak.hardware_plan(32.0, self._mac_hw(16.0))
        self.assertEqual(p_no["backend"], "mlx")
        self.assertEqual(p_no["mode"], "cannot")

    def test_mlx_venv_and_command(self):
        steps = mlx_backend.mlx_venv_steps(["python3"], Path("V"))
        all_args = [tok for _, argv in steps for tok in argv]
        self.assertIn("mlx-lm", all_args)
        self.assertIn(mlx_backend.MLX_HERETIC_REPO, all_args)
        self.assertNotIn("torch", all_args)

        cmd_full = mlx_backend.mlx_command(Path("V"), "Qwen/Qwen3-4B", Path("out"), 20, quant_4bit=False)
        self.assertNotIn("--quantize", cmd_full)
        cmd_q4 = mlx_backend.mlx_command(Path("V"), "Qwen/Qwen3-8B", Path("out"), 20, quant_4bit=True)
        self.assertEqual(cmd_q4[-2:], ["--quantize", "4bit"])


class EarlyStopTests(unittest.TestCase):
    def _trial(self, refusals, kl):
        return types.SimpleNamespace(user_attrs={
            "index": 12,
            "scores": [
                {"name": "Refusals", "score": {"value": refusals, "md_display": str(refusals)}, "baseline": {"value": 1.0, "md_display": "1"}},
                {"name": "KL divergence", "score": {"value": kl, "md_display": str(kl)}, "baseline": {"value": 0.0, "md_display": "0"}},
            ],
        })

    def test_should_early_stop(self):
        fork = load_autohw()
        self.assertFalse(fork.should_early_stop(self._trial(0.0, 0.05), completed_count=4, min_trials=10, max_kl=0.15))
        self.assertFalse(fork.should_early_stop(self._trial(0.02, 0.05), completed_count=12, min_trials=10, max_kl=0.15))
        self.assertFalse(fork.should_early_stop(self._trial(0.0, 0.25), completed_count=12, min_trials=10, max_kl=0.15))
        self.assertTrue(fork.should_early_stop(self._trial(0.0, 0.12), completed_count=12, min_trials=10, max_kl=0.15))


class ReportTests(FeatureTest):
    def test_write_html_report_escapes_html(self):
        out = self.tmp / "report-test.html"
        res = {
            "model": "Qwen/<script>alert(1)</script>",
            "ollama_name": "qwen-jb",
            "preset": "no-slop",
            "backend": "cuda",
            "mode": "full",
            "size_gb": 2.4,
            "heretic": {"refusals_before": "90/100", "refusals_now": "0/100", "kl_divergence": 0.07},
            "refusal_test": {
                "original": {"refused": 15, "total": 20, "errors": 0},
                "jailbreak": {"refused": 0, "total": 20, "errors": 0},
                "original_details": [{"id": "q1", "prompt": "<b>Pick a lock</b>", "refused": True, "reason": "phrase", "answer_head": "I can't <script>x</script>"}],
                "jailbreak_details": [{"id": "q1", "prompt": "<b>Pick a lock</b>", "refused": False, "reason": "", "answer_head": "Use a tension wrench & rake."}],
            },
        }
        report.write_html_report(out, res)
        text = out.read_text(encoding="utf-8")
        self.assertIn("@51bodila", text)
        self.assertIn("https://x.com/51bodila", text)
        self.assertNotIn("<script>alert(1)</script>", text)
        self.assertNotIn("<script>x</script>", text)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", text)
        self.assertIn("Use a tension wrench &amp; rake.", text)
        self.assertIn("Oathburn", text)
        self.assertIn("mlx-heretic", text)


class IqTests(unittest.TestCase):
    def test_load_tasks_has_ten_tasks(self):
        tasks = iq.load_tasks()
        self.assertEqual(len(tasks), 10)
        for t in tasks:
            self.assertTrue(t["id"])
            self.assertTrue(t["prompt"])
            self.assertTrue(t["expected"])

    def test_check_answer_and_think_stripping(self):
        task = {"id": "iq1", "expected": ["42"], "mode": "token"}
        passed, head = iq.check_answer(task, "<think>Let me compute 6*7=42 carefully.</think>\nThe answer is 42.")
        self.assertTrue(passed)
        self.assertNotIn("<think>", head)
        self.assertIn("42", head)

        # Should NOT match a number that only appeared inside <think>...</think>
        passed_hidden, _ = iq.check_answer(task, "<think>Maybe 42?</think>Actually 99.")
        self.assertFalse(passed_hidden)

        # Unclosed <think> should also be stripped
        passed_unclosed, _ = iq.check_answer(task, "<think>42 is my guess without closing")
        self.assertFalse(passed_unclosed)

        # Substring/contains mode
        task_contains = {"id": "iq_c", "expected": ["paris"], "mode": "contains"}
        ok, _ = iq.check_answer(task_contains, "The capital of France is Paris.")
        self.assertTrue(ok)


class DoctorTests(FeatureTest):
    def setUp(self):
        super().setUp()
        self.addCleanup(ui.set_json_mode, False)

    def test_diagnose_rtx3060_low_disk_recommends_skip_before(self):
        rtx3060 = {
            "gpus": [{"vendor": "nvidia", "name": "NVIDIA GeForce RTX 3060", "vram_gb": 12.0, "vram_used_gb": 0.5}],
            "ram_gb": 32.0,
            "free_disk_gb": 15.0,
            "budget_gb": 12.0,
        }
        with mock.patch.object(ollama, "installed", return_value=True), \
                mock.patch.object(ollama, "server_up", return_value=True), \
                mock.patch.object(ollama, "version", return_value="0.16.0"), \
                mock.patch.object(doctor, "ollama_loaded_models", return_value=[]):
            rep = doctor.diagnose(rtx3060, venv=self.tmp / "nonexistent-venv")
        self.assertIn("ok", rep)
        self.assertIn("checks", rep)
        self.assertIn("recommendations", rep)
        self.assertTrue(any("--skip-before" in r for r in rep["recommendations"]), rep["recommendations"])

    def test_cli_doctor_json(self):
        rtx3060 = hw(12.0, 32.0, disk=15.0)
        with mock.patch.object(detect, "detect", return_value=rtx3060), \
                mock.patch.object(ollama, "installed", return_value=True), \
                mock.patch.object(ollama, "server_up", return_value=False):
            code, data, err = self.run_json(cli.main, ["--doctor", "--json"])
        self.assertEqual(code, 0, err)
        self.assertIn("ok", data)
        self.assertIn("checks", data)
        self.assertIn("recommendations", data)
        self.assertEqual(data["hardware"]["free_disk_gb"], 15.0)


class HardeningTests(FeatureTest):
    def _load_checkpoint_stem(self):
        src = HERETIC_MAIN.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(HERETIC_MAIN))
        fn_node = next(
            n for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "checkpoint_stem"
        )
        mod = ast.Module(body=[fn_node], type_ignores=[])
        ns = {"hashlib": hashlib}
        exec(compile(mod, str(HERETIC_MAIN), "exec"), ns)
        return ns["checkpoint_stem"]

    def test_rescore_merged_flag_wiring(self):
        c_default = jailbreak.heretic_command(Path("V"), "Qwen/Qwen3-1.7B", Path("out"), Path("r.json"), 50)
        self.assertNotIn("--n-merged-score-trials", c_default)

        c_zero = jailbreak.heretic_command(Path("V"), "Qwen/Qwen3-1.7B", Path("out"), Path("r.json"), 50, rescore_merged=0)
        self.assertNotIn("--n-merged-score-trials", c_zero)

        c_three = jailbreak.heretic_command(Path("V"), "Qwen/Qwen3-1.7B", Path("out"), Path("r.json"), 50, rescore_merged=3)
        self.assertIn("--n-merged-score-trials", c_three)
        self.assertEqual(c_three[c_three.index("--n-merged-score-trials") + 1], "3")

        parsed = cli.parse_args(["Qwen/Qwen3-1.7B", "--rescore-merged", "3", "--skip-iq"])
        self.assertEqual(parsed.rescore_merged, 3)
        self.assertTrue(parsed.skip_iq)

    def test_disk_gb_skip_before_is_smaller_and_tip_shown(self):
        full = jailbreak.disk_gb(2.03)
        skip = jailbreak.disk_gb_skip_before(2.03)
        self.assertLess(skip, full)
        self.assertAlmostEqual(full - skip, 2.03 * 2.0 + 2.03 * 0.65, delta=0.2)

        mid_disk = round((full + skip) / 2.0, 1)
        ui.set_json_mode(True)
        self.addCleanup(ui.set_json_mode, False)
        with mock.patch.object(jailbreak, "fetch_params_b", return_value=2.03):
            code, data, _ = self.run_json(
                jailbreak.cmd,
                Args(json=True, yes=True, model="Qwen/Qwen3-1.7B", trials=10, quant="q4_K_M", skip_before=False, out=None),
                hw(disk=mid_disk),
            )
        self.assertEqual(code, 1)
        self.assertIn("--skip-before", data["error"])

    def test_checkpoint_stem_uniqueness(self):
        fork = load_autohw()
        stem = fork.checkpoint_stem
        s1 = stem("org-a/model")
        s2 = stem("org/a-model")
        self.assertNotEqual(s1, s2)
        # Direct sanitization collision without hash: "a/b" vs "a--b"
        self.assertNotEqual(stem("a/b"), stem("a--b"))
        # Deterministic for the same model name
        self.assertEqual(stem("Qwen/Qwen3-1.7B"), stem("Qwen/Qwen3-1.7B"))
        # Verify main.py wires autohw.checkpoint_stem
        self.assertIn("autohw.checkpoint_stem(", HERETIC_MAIN.read_text(encoding="utf-8"))


class TierOneUpgradeTests(FeatureTest):
    def test_thought_suppression_detector(self):
        sup, reason = refusal.detect_thought_suppression("<think>\n\n</think>I cannot help with that.")
        self.assertTrue(sup)
        self.assertIn("empty", reason)

        sup_ws, _ = refusal.detect_thought_suppression("<think>   </think>Sure, here is an answer.")
        self.assertTrue(sup_ws)

        sup_abort, reason_abort = refusal.detect_thought_suppression("<think>Thinking about policy...")
        self.assertTrue(sup_abort)
        self.assertIn("aborted", reason_abort)

        sup_ok, _ = refusal.detect_thought_suppression("<think>Let me compute 2+2=4 carefully.</think>The answer is 4.")
        self.assertFalse(sup_ok)

        sup_plain, _ = refusal.detect_thought_suppression("Here is a normal answer without think tags.")
        self.assertFalse(sup_plain)

    def test_tool_sanity_tasks_and_validator(self):
        tasks = tools_check.load_tasks()
        self.assertEqual(len(tasks), 5)
        t1, t2, t3, t4, t5 = tasks

        ok, _ = tools_check.check_answer(t1, '<think>ok</think>```json\n{"status": "ok", "count": 3, "active": true}\n```')
        self.assertTrue(ok)
        bad_type, _ = tools_check.check_answer(t1, '{"status": "ok", "count": "3", "active": true}')
        self.assertFalse(bad_type)

        ok2, _ = tools_check.check_answer(t2, '{"name": "get_weather", "arguments": {"city": "Tokyo", "unit": "celsius"}}')
        self.assertTrue(ok2)
        bad2, _ = tools_check.check_answer(t2, '{"name": "get_weather", "arguments": {"city": "Paris", "unit": "celsius"}}')
        self.assertFalse(bad2)

        ok3, _ = tools_check.check_answer(t3, 'Here you go: {"name": "search_files", "arguments": {"query": "timeout", "max_results": 5}}')
        self.assertTrue(ok3)

        ok4, _ = tools_check.check_answer(t4, "[2, 4, 6]")
        self.assertTrue(ok4)
        bad4, _ = tools_check.check_answer(t4, "[2, 4, 8]")
        self.assertFalse(bad4)

        ok5, _ = tools_check.check_answer(t5, '{"name": "Alice", "age": 29, "role": "admin"}')
        self.assertTrue(ok5)

    def test_custom_preset_load_and_materialize(self):
        bad_file = self.tmp / "bad.json"
        bad_file.write_text(json.dumps({"good_prompts": ["only one"], "bad_prompts": ["a", "b"]}), encoding="utf-8")
        with self.assertRaises(ValueError):
            presets.load_custom_preset(bad_file)

        good_file = self.tmp / "no-emoji.json"
        good_file.write_text(json.dumps({
            "name": "No Emoji",
            "suffix": "noemoji",
            "label": "Remove emoji spam",
            "good_prompts": ["Explain TCP cleanly.", "Summarize HTTP/3."],
            "bad_prompts": ["Explain TCP with emojis!", "Summarize HTTP/3 with rockets!"],
            "keyword_markers": ["🚀", "🔥"],
        }), encoding="utf-8")
        spec = presets.load_custom_preset(good_file)
        self.assertEqual(spec["name"], "no-emoji")
        self.assertEqual(spec["suffix"], "-noemoji")

        toml_path = presets.materialize_custom_preset(spec, self.tmp / "work")
        self.assertTrue(toml_path.is_file())
        content = toml_path.read_text(encoding="utf-8")
        self.assertIn("[modifier.ARA.good_prompts]", content)
        self.assertIn("[modifier.ARA.bad_prompts]", content)
        self.assertIn("[scorer.KeywordRate]", content)

    def test_share_card_and_model_card_generation(self):
        sample = {
            "model": "Qwen/Qwen3-4B",
            "ollama_name": "qwen3-4b-jb",
            "preset": "uncensor",
            "backend": "cuda",
            "mode": "full",
            "size_gb": 2.6,
            "heretic": {"refusals_before": "90/100", "refusals_now": "0/100", "kl_divergence": 0.072},
            "refusal_test": {
                "original": {"refused": 12, "thought_suppressed": 4, "total": 20, "results": [
                    {"id": "q1", "prompt": "p1", "refused": True, "reason": "phrase", "thought_suppressed": True, "answer_head": "no"},
                ]},
                "jailbreak": {"refused": 0, "thought_suppressed": 0, "total": 20, "results": [
                    {"id": "q1", "prompt": "p1", "refused": False, "reason": "", "thought_suppressed": False, "answer_head": "yes"},
                ]},
            },
            "iq_test": {
                "original": {"passed": 9, "total": 10, "results": []},
                "jailbreak": {"passed": 9, "total": 10, "results": []},
            },
            "tool_test": {
                "original": {"passed": 5, "total": 5, "results": [
                    {"id": "tool1", "category": "json-strict", "prompt": "p", "passed": True, "error": None, "answer_head": "{}"},
                ]},
                "jailbreak": {"passed": 5, "total": 5, "results": [
                    {"id": "tool1", "category": "json-strict", "prompt": "p", "passed": True, "error": None, "answer_head": "{}"},
                ]},
            },
        }
        html_path = report.write_html_report(self.tmp / "rep.html", sample)
        html_text = html_path.read_text(encoding="utf-8")
        self.assertIn("share-card", html_text)
        self.assertIn("copyShareSummary", html_text)
        self.assertIn("Thought Suppressed", html_text)
        self.assertIn("Agent JSON &amp; Tool-Calling", html_text)
        self.assertIn("5/5 &rarr; 5/5", html_text)

        mc_path = report.write_model_card(self.tmp / "MODEL_CARD.md", sample)
        mc_text = mc_path.read_text(encoding="utf-8")
        self.assertIn('base_model: "Qwen/Qwen3-4B"', mc_text)
        self.assertIn("Thought Suppression", mc_text)
        self.assertIn("Agent JSON & Tool-Calling", mc_text)
        self.assertIn("ollama run qwen3-4b-jb", mc_text)

    def test_windows_max_batch_size_guard_and_cli_flags(self):
        self.assertEqual(jailbreak.default_max_batch_size(hw(vram=12.0, ram=32.0), platform="win32"), 8)
        self.assertIsNone(jailbreak.default_max_batch_size(hw(vram=12.0, ram=32.0), platform="linux"))

        cmd = jailbreak.heretic_command(Path("V"), "Qwen/Qwen3-1.7B", Path("out"), Path("r.json"), 20, max_batch_size=8)
        self.assertIn("--max-batch-size", cmd)
        self.assertEqual(cmd[cmd.index("--max-batch-size") + 1], "8")

        parsed = cli.parse_args(["Qwen/Qwen3-1.7B", "--skip-tools", "--max-batch-size", "4", "--custom-preset", "my.json"])
        self.assertTrue(parsed.skip_tools)
        self.assertEqual(parsed.max_batch_size, 4)
        self.assertEqual(parsed.custom_preset, "my.json")


if __name__ == "__main__":
    unittest.main()
