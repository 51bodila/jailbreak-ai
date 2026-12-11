"""Command line: ajb [MODEL] [--preset P] [--fast|--deep|--speed S] [--pick] [--doctor] [--yes] [--json] [--trials N] [--out DIR] [--quant Q] [--skip-before] [--skip-iq] [--rescore-merged N] [--no-html]."""

from __future__ import annotations

import argparse
import sys

from ajb import __version__, detect, doctor, jailbreak, ui


def build_parser():
    p = argparse.ArgumentParser(
        prog="ajb",
        description="Remove the refusals from an open-weight model on your own computer (a fork of Heretic by "
                    "Philipp Emanuel Weidmann), build an Ollama model and show refusals before and after.")
    jailbreak.add_arguments(p)
    p.add_argument("--yes", action="store_true", help="answer yes to the questions (a first run over 20 GB still asks)")
    p.add_argument("--json", action="store_true", help="print machine-readable output only")
    p.add_argument("--version", action="version", version="ajb " + __version__)
    return p


def parse_args(argv=None):
    return jailbreak.resolve_args(build_parser().parse_args(argv))


def main(argv=None):
    args = parse_args(argv)
    ui.set_json_mode(args.json)
    try:
        hw = detect.detect()
    except Exception as e:  # detection must not stop the run: the plan will say "cannot" with a reason
        ui.warn("Could not read the hardware (%s)." % e)
        hw = {"gpus": [], "ram_gb": 0, "free_disk_gb": None, "budget_gb": 0}
    if getattr(args, "doctor", False):
        rep = doctor.diagnose(hw)
        if args.json:
            ui.print_json(rep)
        else:
            doctor.print_doctor(rep)
            ui.footer()
        return 0
    try:
        code = jailbreak.cmd(args, hw)
    except KeyboardInterrupt:
        ui.err("Stopped.")
        return 130
    if not args.json:
        ui.footer()
    return code


if __name__ == "__main__":
    sys.exit(main())
