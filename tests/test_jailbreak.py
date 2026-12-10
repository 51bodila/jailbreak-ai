"""Tests for ajb (stdlib unittest; no network, no torch, no Ollama)."""

from __future__ import annotations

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

from ajb import cli, jailbreak, modelfile, ollama, refusal, state, ui  # noqa: E402

AUTOHW = ROOT / "heretic" / "src" / "heretic" / "autohw.py"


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


if __name__ == "__main__":
    unittest.main()
