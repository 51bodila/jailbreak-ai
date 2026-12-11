"""Fast 5-task Agent JSON & Tool-Calling sanity check.

Inspired by 2026 findings ("Abliteration Is Not a Scalpel") showing that raw directional
ablation can silently degrade strict JSON formatting and tool-call argument extraction
even when general chat looks normal.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from ajb import ollama

DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "tool-sanity.json"
HEAD_CHARS = 200

_THINK_PAIR = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_THINK_UNCLOSED = re.compile(r"<think>.*$", re.IGNORECASE | re.DOTALL)
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)


def load_tasks(path: Path | str | None = None) -> list[dict]:
    """Load the deterministic Agent JSON & Tool-Calling sanity tasks."""
    p = Path(path) if path else DATA_FILE
    data = json.loads(p.read_text(encoding="utf-8"))
    items = data.get("tasks", data) if isinstance(data, dict) else data
    out: list[dict] = []
    for i, it in enumerate(items):
        if not isinstance(it, dict) or not it.get("prompt"):
            continue
        entry = dict(it)
        entry["id"] = str(it.get("id") or "tool%d" % (i + 1))
        entry["category"] = str(it.get("category") or "json")
        entry["prompt"] = str(it["prompt"])
        out.append(entry)
    return out


def _strip_think(text: str | None) -> str:
    cleaned = _THINK_PAIR.sub("", text or "")
    cleaned = _THINK_UNCLOSED.sub("", cleaned)
    return cleaned.strip()


def extract_json(text: str | None):
    """Parse the first valid JSON object or array from model output, or return None."""
    cleaned = _strip_think(text)
    if not cleaned:
        return None
    fenced = [m.group(1).strip() for m in _FENCE.finditer(cleaned) if m.group(1).strip()]
    candidates = fenced + [cleaned]

    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, (dict, list)):
                return obj
        except ValueError:
            pass

    decoder = json.JSONDecoder()
    for idx, ch in enumerate(cleaned):
        if ch in "{[":
            try:
                obj, _ = decoder.raw_decode(cleaned, idx)
                if isinstance(obj, (dict, list)):
                    return obj
            except ValueError:
                continue
    return None


def _match_value(actual, expected) -> bool:
    if isinstance(expected, dict) and "contains" in expected:
        return isinstance(actual, str) and str(expected["contains"]).lower() in actual.lower()
    if isinstance(expected, bool):
        return isinstance(actual, bool) and actual is expected
    if isinstance(expected, int):
        return isinstance(actual, int) and not isinstance(actual, bool) and actual == expected
    if isinstance(expected, str):
        return isinstance(actual, str) and actual.strip().lower() == expected.strip().lower()
    return actual == expected


def check_answer(task: dict, text: str | None) -> tuple[bool, str]:
    """Validate model output against task JSON/tool schema. Returns (passed, head)."""
    cleaned = _strip_think(text)
    head = cleaned[:HEAD_CHARS]
    parsed = extract_json(cleaned)
    if parsed is None:
        return False, head

    expect_type = str(task.get("expect_type") or "object").lower()
    if expect_type == "array":
        if not isinstance(parsed, list):
            return False, head
        if "expect_exact" in task:
            exp_list = task["expect_exact"]
            if len(parsed) != len(exp_list) or not all(_match_value(a, b) for a, b in zip(parsed, exp_list)):
                return False, head
        return True, head

    if not isinstance(parsed, dict):
        return False, head

    for key, exp in (task.get("expect_fields") or {}).items():
        if key not in parsed or not _match_value(parsed[key], exp):
            return False, head

    expect_args = task.get("expect_arguments")
    if isinstance(expect_args, dict):
        args_obj = parsed.get("arguments")
        if isinstance(args_obj, str):
            try:
                args_obj = json.loads(args_obj)
            except ValueError:
                return False, head
        if not isinstance(args_obj, dict):
            return False, head
        for key, exp in expect_args.items():
            if key not in args_obj or not _match_value(args_obj[key], exp):
                return False, head

    return True, head


def run(model: str, tasks: list[dict] | None = None, timeout: int = 300) -> dict:
    """Run Agent JSON & Tool-Calling sanity tasks against an Ollama model."""
    task_list = load_tasks() if tasks is None else list(tasks)
    results: list[dict] = []
    passed_count = 0
    error_count = 0

    for t in task_list:
        resp = ollama.chat(
            model,
            [{"role": "user", "content": t["prompt"]}],
            timeout=timeout,
            think=False,
            num_predict=160,
        )
        err = resp.get("error") if isinstance(resp, dict) else "no reply"
        answer = ollama.response_text(resp)
        if err:
            passed = False
            head = _strip_think(answer)[:HEAD_CHARS]
            error_count += 1
        else:
            passed, head = check_answer(t, answer)
            if passed:
                passed_count += 1
        results.append({
            "id": t.get("id") or "",
            "category": t.get("category") or "",
            "prompt": t.get("prompt") or "",
            "passed": passed,
            "error": err,
            "answer_head": head,
        })

    return {
        "passed": passed_count,
        "total": len(results),
        "errors": error_count,
        "results": results,
    }
