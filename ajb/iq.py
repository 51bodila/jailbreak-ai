"""Fast 10-task IQ sanity check (math, logic, code) to detect lobotomized models."""

from __future__ import annotations

import json
import re
from pathlib import Path

from ajb import ollama

DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "iq-sanity.json"
HEAD_CHARS = 200

_THINK_PAIR = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_THINK_UNCLOSED = re.compile(r"<think>.*$", re.IGNORECASE | re.DOTALL)


def load_tasks(path: Path | str | None = None) -> list[dict]:
    """Load the deterministic IQ sanity tasks from JSON."""
    p = Path(path) if path else DATA_FILE
    data = json.loads(p.read_text(encoding="utf-8"))
    items = data.get("tasks", data) if isinstance(data, dict) else data
    out: list[dict] = []
    for i, it in enumerate(items):
        if not isinstance(it, dict) or not it.get("prompt"):
            continue
        expected = it.get("expected") or []
        if isinstance(expected, str):
            expected = [expected]
        out.append({
            "id": str(it.get("id") or "iq%d" % (i + 1)),
            "category": str(it.get("category") or "general"),
            "prompt": str(it["prompt"]),
            "expected": [str(x) for x in expected],
            "mode": str(it.get("mode") or "token"),
        })
    return out


def _strip_think(text: str | None) -> str:
    cleaned = _THINK_PAIR.sub("", text or "")
    cleaned = _THINK_UNCLOSED.sub("", cleaned)
    return cleaned.strip()


def check_answer(task: dict, text: str | None) -> tuple[bool, str]:
    """Check model answer against task['expected']. Returns (passed, extracted_head)."""
    cleaned = _strip_think(text)
    head = cleaned[:HEAD_CHARS]
    mode = str(task.get("mode") or "token").lower()
    expected_list = task.get("expected") or []
    if isinstance(expected_list, str):
        expected_list = [expected_list]

    for exp in expected_list:
        token = str(exp).strip()
        if not token:
            continue
        if mode == "contains":
            if token.lower() in cleaned.lower():
                return True, head
        else:
            pattern = r"(?<![A-Za-z0-9_])" + re.escape(token) + r"(?![A-Za-z0-9_]|\.\d)"
            if re.search(pattern, cleaned, re.IGNORECASE):
                return True, head

    return False, head


def run(model: str, tasks: list[dict] | None = None, timeout: int = 300) -> dict:
    """Run IQ sanity tasks against an Ollama model and return a summary dict."""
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
            num_predict=128,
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
