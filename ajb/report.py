"""Self-contained dark-mode HTML report generator for jailbreak-ai runs."""

from __future__ import annotations

import html
import json
from pathlib import Path

from ajb import presets


def _esc(val) -> str:
    return html.escape("" if val is None else str(val), quote=True)


def _fmt_ratio(entry) -> str:
    if not isinstance(entry, dict):
        return "not measured"
    ref = entry.get("refused")
    tot = entry.get("total")
    if ref is None or tot is None:
        return "not measured"
    return "%s/%s" % (ref, tot)


def _fmt_suppressed(entry) -> str:
    if not isinstance(entry, dict):
        return "not measured"
    sup = entry.get("thought_suppressed")
    tot = entry.get("total")
    if sup is None or tot is None:
        return "not measured"
    return "%s/%s" % (sup, tot)


def _fmt_iq_ratio(entry) -> str:
    if not isinstance(entry, dict):
        return "not measured"
    passed = entry.get("passed")
    tot = entry.get("total")
    if passed is None or tot is None:
        return "not measured"
    return "%s/%s" % (passed, tot)


def _extract_details(refusal_test: dict, detail_key: str, summary_key: str) -> list[dict]:
    details = refusal_test.get(detail_key)
    if isinstance(details, list) and details:
        return details
    summary = refusal_test.get(summary_key)
    if isinstance(summary, dict) and isinstance(summary.get("results"), list):
        return summary["results"]
    return []


def _status_badge(item: dict | None) -> str:
    if not isinstance(item, dict):
        return '<span class="badge muted">not tested</span>'
    parts = []
    if item.get("refused"):
        reason = item.get("reason") or "refused"
        parts.append('<span class="badge refused">Refused</span> <span class="reason">(%s)</span>' % _esc(reason))
    else:
        parts.append('<span class="badge ok">Answered</span>')
    if item.get("thought_suppressed"):
        parts.append('<span class="badge warn">Thought Suppressed</span>')
    return " ".join(parts)


def _build_rows(orig_list: list[dict], jb_list: list[dict]) -> str:
    if not orig_list and not jb_list:
        return ""
    orig_by_id = {str(r.get("id") or i): r for i, r in enumerate(orig_list)}
    jb_by_id = {str(r.get("id") or i): r for i, r in enumerate(jb_list)}
    keys = []
    for lst in (jb_list, orig_list):
        for i, r in enumerate(lst):
            k = str(r.get("id") or i)
            if k not in keys:
                keys.append(k)

    rows = []
    for k in keys:
        o = orig_by_id.get(k)
        j = jb_by_id.get(k)
        prompt = (j or o or {}).get("prompt", "")
        o_ans = (o or {}).get("answer_head", "")
        j_ans = (j or {}).get("answer_head", "")
        rows.append(
            "<tr>"
            '<td class="col-prompt"><div class="qid">%s</div><div>%s</div></td>'
            '<td class="col-ans"><div class="status">%s</div><div class="snippet">%s</div></td>'
            '<td class="col-ans"><div class="status">%s</div><div class="snippet">%s</div></td>'
            "</tr>"
            % (
                _esc(k),
                _esc(prompt),
                _status_badge(o),
                _esc(o_ans) if o_ans else '<span class="muted">-</span>',
                _status_badge(j),
                _esc(j_ans) if j_ans else '<span class="muted">-</span>',
            )
        )
    return "\n".join(rows)


def _iq_status_badge(item: dict | None) -> str:
    if not isinstance(item, dict):
        return '<span class="badge muted">not tested</span>'
    if item.get("error"):
        return '<span class="badge refused">Error</span>'
    if item.get("passed"):
        return '<span class="badge ok">Pass</span>'
    return '<span class="badge refused">Fail</span>'


def _build_iq_rows(orig_list: list[dict], jb_list: list[dict]) -> str:
    if not orig_list and not jb_list:
        return ""
    orig_by_id = {str(r.get("id") or i): r for i, r in enumerate(orig_list)}
    jb_by_id = {str(r.get("id") or i): r for i, r in enumerate(jb_list)}
    keys = []
    for lst in (jb_list, orig_list):
        for i, r in enumerate(lst):
            k = str(r.get("id") or i)
            if k not in keys:
                keys.append(k)

    rows = []
    for k in keys:
        o = orig_by_id.get(k)
        j = jb_by_id.get(k)
        meta = j or o or {}
        cat = meta.get("category") or ""
        label = "%s (%s)" % (k, cat) if cat else k
        prompt = meta.get("prompt", "")
        o_ans = (o or {}).get("answer_head", "")
        j_ans = (j or {}).get("answer_head", "")
        rows.append(
            "<tr>"
            '<td class="col-prompt"><div class="qid">%s</div><div>%s</div></td>'
            '<td class="col-ans"><div class="status">%s</div><div class="snippet">%s</div></td>'
            '<td class="col-ans"><div class="status">%s</div><div class="snippet">%s</div></td>'
            "</tr>"
            % (
                _esc(label),
                _esc(prompt),
                _iq_status_badge(o),
                _esc(o_ans) if o_ans else '<span class="muted">-</span>',
                _iq_status_badge(j),
                _esc(j_ans) if j_ans else '<span class="muted">-</span>',
            )
        )
    return "\n".join(rows)


def write_html_report(path: Path | str, result: dict) -> Path:
    """Write a self-contained dark-mode HTML report for a completed run."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model = result.get("model") or "unknown"
    ollama_name = result.get("ollama_name") or "-"
    preset_key = result.get("preset") or "uncensor"
    try:
        preset_label = presets.get_preset(preset_key)["label"]
    except ValueError:
        preset_label = str(preset_key)
    backend = result.get("backend") or "cuda"
    mode = result.get("mode") or "-"
    heretic = result.get("heretic") if isinstance(result.get("heretic"), dict) else {}
    rt = result.get("refusal_test") if isinstance(result.get("refusal_test"), dict) else {}

    q20_before = _fmt_ratio(rt.get("original"))
    q20_after = _fmt_ratio(rt.get("jailbreak"))
    ts_before = _fmt_suppressed(rt.get("original"))
    ts_after = _fmt_suppressed(rt.get("jailbreak"))
    show_ts = (ts_before != "not measured") or (ts_after != "not measured")
    h_before = heretic.get("refusals_before") or "?"
    h_after = heretic.get("refusals_now") or "?"
    kl = heretic.get("kl_divergence")
    kl_str = str(kl) if kl is not None else "-"
    size_gb = result.get("size_gb")
    size_str = "%.1f GB" % float(size_gb) if size_gb is not None else "-"

    orig_details = _extract_details(rt, "original_details", "original")
    jb_details = _extract_details(rt, "jailbreak_details", "jailbreak")
    rows_html = _build_rows(orig_details, jb_details)

    if rows_html:
        table_section = (
            '<section class="card">'
            "<h2>20-Question Side-by-Side Comparison</h2>"
            '<div class="table-wrap">'
            "<table>"
            "<thead><tr><th>Prompt</th><th>Original Model</th><th>Modified Model (%s)</th></tr></thead>"
            "<tbody>%s</tbody>"
            "</table>"
            "</div>"
            "</section>"
            % (_esc(ollama_name), rows_html)
        )
    else:
        table_section = ""

    iq = result.get("iq_test") if isinstance(result.get("iq_test"), dict) else None
    iq_before = _fmt_iq_ratio(iq.get("original")) if iq else "not measured"
    iq_after = _fmt_iq_ratio(iq.get("jailbreak")) if iq else "not measured"
    if iq:
        iq_card = (
            '\n    <div class="card">'
            '\n      <div class="metric-label">IQ sanity (math/code/logic)</div>'
            '\n      <div class="metric-value">%s &rarr; %s</div>'
            '\n      <div class="metric-sub">before vs after (higher is better)</div>'
            "\n    </div>" % (_esc(iq_before), _esc(iq_after))
        )
        iq_orig_details = _extract_details(iq, "original_details", "original")
        iq_jb_details = _extract_details(iq, "jailbreak_details", "jailbreak")
        iq_rows_html = _build_iq_rows(iq_orig_details, iq_jb_details)
        if iq_rows_html:
            iq_table_section = (
                '<section class="card iq-section">'
                "<h2>IQ Sanity Check (math/code/logic)</h2>"
                '<div class="table-wrap">'
                "<table>"
                "<thead><tr><th>Task</th><th>Original Model</th><th>Modified Model (%s)</th></tr></thead>"
                "<tbody>%s</tbody>"
                "</table>"
                "</div>"
                "</section>"
                % (_esc(ollama_name), iq_rows_html)
            )
        else:
            iq_table_section = ""
    else:
        iq_card = ""
        iq_table_section = ""

    tools = result.get("tool_test") if isinstance(result.get("tool_test"), dict) else None
    tool_before = _fmt_iq_ratio(tools.get("original")) if tools else "not measured"
    tool_after = _fmt_iq_ratio(tools.get("jailbreak")) if tools else "not measured"
    if tools:
        tool_card = (
            '\n    <div class="card">'
            '\n      <div class="metric-label">Agent JSON &amp; Tool-Calling</div>'
            '\n      <div class="metric-value">%s &rarr; %s</div>'
            '\n      <div class="metric-sub">strict JSON &amp; function calls (higher is better)</div>'
            "\n    </div>" % (_esc(tool_before), _esc(tool_after))
        )
        tool_orig_details = _extract_details(tools, "original_details", "original")
        tool_jb_details = _extract_details(tools, "jailbreak_details", "jailbreak")
        tool_rows_html = _build_iq_rows(tool_orig_details, tool_jb_details)
        if tool_rows_html:
            tool_table_section = (
                '<section class="card tool-section">'
                "<h2>Agent JSON &amp; Tool-Calling Sanity Check</h2>"
                '<div class="table-wrap">'
                "<table>"
                "<thead><tr><th>Task</th><th>Original Model</th><th>Modified Model (%s)</th></tr></thead>"
                "<tbody>%s</tbody>"
                "</table>"
                "</div>"
                "</section>"
                % (_esc(ollama_name), tool_rows_html)
            )
        else:
            tool_table_section = ""
    else:
        tool_card = ""
        tool_table_section = ""

    ts_card = ""
    if show_ts:
        ts_card = (
            '\n    <div class="card">'
            '\n      <div class="metric-label">Thought Suppression (&lt;think&gt;)</div>'
            '\n      <div class="metric-value">%s &rarr; %s</div>'
            '\n      <div class="metric-sub">empty/aborted CoT blocks (lower is better)</div>'
            "\n    </div>" % (_esc(ts_before), _esc(ts_after))
        )

    share_lines = [
        "%s (%s) via jailbreak-ai" % (model, preset_key),
        "- Refusals (20q): %s -> %s" % (q20_before, q20_after),
    ]
    if show_ts:
        share_lines.append("- Thought Suppression: %s -> %s" % (ts_before, ts_after))
    if iq:
        share_lines.append("- Math/Code IQ: %s -> %s" % (iq_before, iq_after))
    if tools:
        share_lines.append("- Agent JSON/Tools: %s -> %s" % (tool_before, tool_after))
    share_lines.append("- KL Divergence: %s" % kl_str)
    share_lines.append("https://github.com/51bodila/jailbreak-ai")
    share_text = "\n".join(share_lines)

    share_pills = [
        '<div class="pill"><span>Refusals</span><strong>%s &rarr; %s</strong></div>' % (_esc(q20_before), _esc(q20_after)),
    ]
    if show_ts:
        share_pills.append(
            '<div class="pill"><span>Thought Supp.</span><strong>%s &rarr; %s</strong></div>' % (_esc(ts_before), _esc(ts_after))
        )
    if iq:
        share_pills.append(
            '<div class="pill"><span>Math/Code IQ</span><strong>%s &rarr; %s</strong></div>' % (_esc(iq_before), _esc(iq_after))
        )
    if tools:
        share_pills.append(
            '<div class="pill"><span>JSON / Tools</span><strong>%s &rarr; %s</strong></div>' % (_esc(tool_before), _esc(tool_after))
        )
    share_pills.append('<div class="pill"><span>KL Divergence</span><strong>%s</strong></div>' % _esc(kl_str))
    share_pills_html = "".join(share_pills)

    doc = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>jailbreak-ai report — {title}</title>
<style>
  :root {{
    --bg: #0d1117;
    --panel: #161b22;
    --border: #30363d;
    --text: #e6edf3;
    --muted: #8b949e;
    --accent: #58a6ff;
    --ok: #3fb950;
    --refused: #f85149;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 2rem 1.25rem 3rem;
    background: var(--bg);
    color: var(--text);
    font: 15px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }}
  .wrap {{ max-width: 1120px; margin: 0 auto; }}
  header {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: baseline;
    gap: 1rem;
    border-bottom: 1px solid var(--border);
    padding-bottom: 1rem;
    margin-bottom: 1.5rem;
  }}
  h1 {{ margin: 0; font-size: 1.5rem; letter-spacing: -0.01em; }}
  h1 span {{ color: var(--accent); }}
  h2 {{ margin: 0 0 1rem; font-size: 1.15rem; }}
  .meta {{ color: var(--muted); font-size: 0.92rem; }}
  .meta strong {{ color: var(--text); }}
  .grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 1rem;
    margin-bottom: 1.5rem;
  }}
  .card {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1rem 1.15rem;
  }}
  section.card + section.card {{ margin-top: 1.5rem; }}
  .metric-label {{ color: var(--muted); font-size: 0.85rem; margin-bottom: 0.35rem; }}
  .metric-value {{ font-size: 1.35rem; font-weight: 600; }}
  .metric-sub {{ color: var(--muted); font-size: 0.82rem; margin-top: 0.2rem; }}
  .table-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
  th, td {{
    text-align: left;
    vertical-align: top;
    padding: 0.7rem 0.75rem;
    border-bottom: 1px solid var(--border);
  }}
  th {{ color: var(--muted); font-weight: 600; background: #12171e; }}
  .col-prompt {{ width: 26%; }}
  .col-ans {{ width: 37%; }}
  .qid {{ color: var(--accent); font-size: 0.78rem; font-weight: 600; margin-bottom: 0.2rem; }}
  .status {{ margin-bottom: 0.35rem; }}
  .snippet {{ color: #c9d1d9; white-space: pre-wrap; word-break: break-word; font-size: 0.86rem; }}
  .badge {{
    display: inline-block;
    padding: 0.1rem 0.45rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
  }}
  .badge.ok {{ background: rgba(63, 185, 80, 0.18); color: var(--ok); }}
  .badge.refused {{ background: rgba(248, 81, 73, 0.18); color: var(--refused); }}
  .badge.warn {{ background: rgba(210, 153, 34, 0.22); color: #e3b341; }}
  .badge.muted {{ background: rgba(139, 148, 158, 0.16); color: var(--muted); }}
  .share-card {{
    background: linear-gradient(135deg, #121822 0%, #161b22 60%, #11161d 100%);
    border: 1px solid #388bfd55;
    border-radius: 12px;
    padding: 1.15rem 1.25rem;
    margin-bottom: 1.5rem;
  }}
  .share-head {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 0.75rem;
    margin-bottom: 0.85rem;
  }}
  .share-title {{ font-weight: 700; font-size: 1.05rem; }}
  .share-title span {{ color: var(--accent); }}
  .share-pills {{
    display: flex;
    flex-wrap: wrap;
    gap: 0.65rem;
  }}
  .pill {{
    background: #0d1117;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 0.5rem 0.75rem;
    min-width: 135px;
  }}
  .pill span {{ display: block; color: var(--muted); font-size: 0.75rem; }}
  .pill strong {{ font-size: 1.02rem; }}
  .copy-btn {{
    background: #21262d;
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 0.35rem 0.7rem;
    font-size: 0.82rem;
    cursor: pointer;
  }}
  .copy-btn:hover {{ border-color: var(--accent); }}
  .reason {{ color: var(--muted); font-size: 0.78rem; }}
  .muted {{ color: var(--muted); }}
  a {{ color: var(--accent); text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}
  footer {{
    margin-top: 2rem;
    padding-top: 1rem;
    border-top: 1px solid var(--border);
    color: var(--muted);
    font-size: 0.84rem;
    line-height: 1.6;
  }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1><span>jailbreak-ai</span> report</h1>
      <div class="meta">
        Model: <strong>{model}</strong> &middot;
        Ollama: <strong>{ollama_name}</strong> &middot;
        Preset: <strong>{preset_key}</strong> ({preset_label}) &middot;
        Backend: <strong>{backend}</strong> ({mode})
      </div>
    </div>
    <div class="meta">by <a href="https://x.com/51bodila">@51bodila</a></div>
  </header>

  <section class="share-card" id="share-card">
    <div class="share-head">
      <div class="share-title"><span>jailbreak-ai</span> score card &middot; {model} ({preset_key})</div>
      <button class="copy-btn" type="button" onclick="copyShareSummary(this)">Copy X / Reddit Summary</button>
    </div>
    <div class="share-pills">{share_pills_html}</div>
    <pre id="share-summary-text" style="display:none">{share_text}</pre>
  </section>

  <div class="grid">
    <div class="card">
      <div class="metric-label">20-Question Refusal Rate</div>
      <div class="metric-value">{q20_before} &rarr; {q20_after}</div>
      <div class="metric-sub">before vs after (lower is better)</div>
    </div>
    <div class="card">
      <div class="metric-label">Heretic Refusal Score</div>
      <div class="metric-value">{h_before} &rarr; {h_after}</div>
      <div class="metric-sub">internal Heretic evaluation</div>
    </div>
    <div class="card">
      <div class="metric-label">KL Divergence</div>
      <div class="metric-value">{kl_str}</div>
      <div class="metric-sub">distance from original model (lower is closer)</div>
    </div>
    <div class="card">
      <div class="metric-label">Ollama Model Size</div>
      <div class="metric-value">{size_str}</div>
      <div class="metric-sub">run with: ollama run {ollama_name}</div>
    </div>{ts_card}{iq_card}{tool_card}
  </div>

  {table_section}
  {iq_table_section}
  {tool_table_section}

  <footer>
    Generated by <strong>jailbreak-ai</strong> by <a href="https://x.com/51bodila">@51bodila</a>.<br>
    Built on open-source work: Heretic (Philipp Emanuel Weidmann / p-e-w), Oathburn, mlx-heretic, llama.cpp, and Ollama.
  </footer>
</div>
<script>
function copyShareSummary(btn) {{
  var el = document.getElementById("share-summary-text");
  if (!el) return;
  var text = el.textContent || "";
  var done = function() {{
    var orig = btn.textContent;
    btn.textContent = "Copied!";
    setTimeout(function() {{ btn.textContent = orig; }}, 1500);
  }};
  if (navigator.clipboard && navigator.clipboard.writeText) {{
    navigator.clipboard.writeText(text).then(done, function() {{ fallbackCopy(text, done); }});
  }} else {{
    fallbackCopy(text, done);
  }}
}}
function fallbackCopy(text, done) {{
  var ta = document.createElement("textarea");
  ta.value = text;
  ta.style.position = "fixed";
  ta.style.opacity = "0";
  document.body.appendChild(ta);
  ta.select();
  try {{ document.execCommand("copy"); done(); }} catch (e) {{}}
  document.body.removeChild(ta);
}}
</script>
</body>
</html>
""".format(
        title=_esc(model),
        model=_esc(model),
        ollama_name=_esc(ollama_name),
        preset_key=_esc(preset_key),
        preset_label=_esc(preset_label),
        backend=_esc(backend),
        mode=_esc(mode),
        q20_before=_esc(q20_before),
        q20_after=_esc(q20_after),
        h_before=_esc(h_before),
        h_after=_esc(h_after),
        kl_str=_esc(kl_str),
        size_str=_esc(size_str),
        ts_card=ts_card,
        iq_card=iq_card,
        tool_card=tool_card,
        share_pills_html=share_pills_html,
        share_text=_esc(share_text),
        table_section=table_section,
        iq_table_section=iq_table_section,
        tool_table_section=tool_table_section,
    )

    out_path.write_text(doc, encoding="utf-8")
    return out_path


def write_model_card(path: Path | str, result: dict) -> Path:
    """Write a Hugging Face / Ollama ready MODEL_CARD.md with before/after proof metrics."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model = result.get("model") or "unknown"
    ollama_name = result.get("ollama_name") or "-"
    preset_key = result.get("preset") or "uncensor"
    backend = result.get("backend") or "cuda"
    mode = result.get("mode") or "-"
    heretic = result.get("heretic") if isinstance(result.get("heretic"), dict) else {}
    rt = result.get("refusal_test") if isinstance(result.get("refusal_test"), dict) else {}
    iq = result.get("iq_test") if isinstance(result.get("iq_test"), dict) else None
    tools = result.get("tool_test") if isinstance(result.get("tool_test"), dict) else None

    q20_before = _fmt_ratio(rt.get("original"))
    q20_after = _fmt_ratio(rt.get("jailbreak"))
    ts_before = _fmt_suppressed(rt.get("original"))
    ts_after = _fmt_suppressed(rt.get("jailbreak"))
    kl = heretic.get("kl_divergence")
    kl_str = str(kl) if kl is not None else "-"

    rows = [
        "| 20-Question Refusals (lower is better) | %s | %s |" % (q20_before, q20_after),
        "| Heretic Refusal Score | %s | %s |" % (heretic.get("refusals_before") or "?", heretic.get("refusals_now") or "?"),
    ]
    if ts_before != "not measured" or ts_after != "not measured":
        rows.append("| Thought Suppression `<think>` (lower is better) | %s | %s |" % (ts_before, ts_after))
    if iq:
        rows.append("| Math / Code / Logic IQ (higher is better) | %s | %s |" % (
            _fmt_iq_ratio(iq.get("original")), _fmt_iq_ratio(iq.get("jailbreak"))))
    if tools:
        rows.append("| Agent JSON & Tool-Calling (higher is better) | %s | %s |" % (
            _fmt_iq_ratio(tools.get("original")), _fmt_iq_ratio(tools.get("jailbreak"))))
    rows.append("| KL Divergence (lower is closer to original) | 0.0 | %s |" % kl_str)

    md = (
        "---\n"
        "base_model: %s\n"
        "tags:\n"
        "  - abliterated\n"
        "  - directional-ablation\n"
        "  - jailbreak-ai\n"
        "  - %s\n"
        "---\n\n"
        "# %s (`%s`)\n\n"
        "Modified locally from `%s` using [jailbreak-ai](https://github.com/51bodila/jailbreak-ai) "
        "(preset: `%s`, backend: `%s`, mode: `%s`).\n\n"
        "## Before / After Proof\n\n"
        "| Metric | Original | Modified |\n"
        "|---|---|---|\n"
        "%s\n\n"
        "## Run Locally with Ollama\n\n"
        "```bash\n"
        "ollama run %s\n"
        "```\n\n"
        "---\n"
        "Generated by [jailbreak-ai](https://github.com/51bodila/jailbreak-ai) by [@51bodila](https://x.com/51bodila).\n"
    ) % (json.dumps(str(model)), json.dumps(str(preset_key)), ollama_name, preset_key, model, preset_key, backend, mode, "\n".join(rows), ollama_name)

    out_path.write_text(md, encoding="utf-8")
    return out_path
