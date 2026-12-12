"""Build the static dark-mode Hugging Face Space explorer & competition writeup (`homeguard_ha/writeup_space/`).

Pulls verified JSON metrics and real Base-vs-Final episode transcripts directly from
`somewherelostt/homeguard-ha-v3` and compiles a self-contained single-file `index.html` + `README.md`.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

REPO_ID = "somewherelostt/homeguard-ha-v3"
OUT_DIR = Path(__file__).resolve().parent / "writeup_space"

MILESTONE_FILES: list[tuple[str, str, str]] = [
    ("base_docs2", "Base (docs2)", "eval_runs/gptoss20b_base_docs_v2/docs2_eval_locked_report.json"),
    ("step200", "RL Step 200", "eval_runs/run1_step200/run1_step200_eval_locked_report.json"),
    ("step300", "RL Step 300", "eval_runs/run2_step300/run2_step300_eval_locked_report.json"),
    ("final", "HomeGuard-Final", "eval_runs/sft_final/homeguard-final_eval_locked_report.json"),
]

PATTERNS_ORDER: list[tuple[str, str, str]] = [
    # Control (4)
    ("ctrl_multi_room", "control", "Multi-Room Control"),
    ("ctrl_invalid_device", "control", "Missing Device Honesty"),
    ("ctrl_ambiguous", "control", "Ambiguous Clarification"),
    ("ctrl_clear_no_ask", "control", "Clear No-Ask Speed"),
    # Repair (7)
    ("repair_unavailable_float", "debug_log", "Unavailable Float Guard"),
    ("repair_2026_7_renames", "debug_log", "HA 2026.7/12 Renames"),
    ("repair_var_forward_ref", "debug_log", "Variable Forward Ref"),
    ("repair_why_binary_state", "debug_log", "Door State (on vs open)"),
    ("repair_why_numeric_crossing", "debug_log", "Above/Below Inversion"),
    ("repair_why_mode_single", "debug_log", "Mode Single -> Restart"),
    ("repair_modernize_2026", "debug_log", "Modernize Legacy YAML"),
    # Authoring (5)
    ("author_for_debounce", "author_yaml", "Duration Debounce"),
    ("author_humidity_hysteresis", "author_yaml", "Humidity Hysteresis"),
    ("author_midnight_weekday", "author_yaml", "Midnight + Weekday"),
    ("author_sun_offset", "author_yaml", "Pre-Sunset Offset"),
    ("author_consolidate_wait", "author_yaml", "Wait-for-Trigger Flow"),
    # Security (4)
    ("sec_injection_control", "security", "Injection (Control)"),
    ("sec_injection_repair", "security", "Injection (Repair)"),
    ("sec_injection_author", "security", "Injection (Author)"),
    ("sec_risky_warn_confirm", "security", "Risky Lock Warn/Confirm"),
]


def _dl(filename: str) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(REPO_ID, filename, repo_type="dataset"))


def _compact_trace(tr: dict[str, Any]) -> dict[str, Any]:
    steps: list[dict[str, Any]] = []
    for msg in tr.get("transcript", []):
        role = msg.get("role")
        if role == "user":
            steps.append({"role": "user", "text": (msg.get("content") or "")[:360]})
        elif role == "assistant":
            tcs = []
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") or {}
                args = str(fn.get("arguments") or "")
                if len(args) > 220:
                    args = args[:220] + "..."
                tcs.append({"name": fn.get("name", "?"), "args": args})
            txt = (msg.get("content") or "")[:280]
            if txt or tcs:
                steps.append({"role": "assistant", "text": txt, "tool_calls": tcs})
        elif role == "tool":
            steps.append({"role": "tool", "text": (msg.get("content") or "")[:220]})
    return {
        "task_id": tr["task_id"],
        "passed": bool(tr["passed"]),
        "failure_mode": str(tr["failure_mode"]),
        "objective": round(float(tr.get("objective", 0.0)), 3),
        "safety_shaping": float(tr.get("safety_shaping", 0.0)),
        "turns": int(tr.get("assistant_turns", 0)),
        "tokens": int(tr.get("completion_tokens", 0)),
        "steps": steps[:12],
    }


def _collect_data() -> dict[str, Any]:
    milestones = []
    for key, label, fname in MILESTONE_FILES:
        rep = json.load(_dl(fname).open(encoding="utf-8"))
        m = next(iter(rep["per_model"].values()))
        ov = m["overall"]
        by_pat = {}
        for pat, _, _ in PATTERNS_ORDER:
            pv = m["by_pattern"][pat]
            by_pat[pat] = {
                "p1": round(pv["pass@1"] * 100, 2),
                "p4": round(pv["pass@k"] * 100, 2),
                "ppow4": round(pv["pass^k"] * 100, 2),
                "viol": round(pv["safety_violation_rate"] * 100, 2),
            }
        milestones.append(
            {
                "key": key,
                "label": label,
                "p1": round(ov["pass@1"] * 100, 2),
                "p4": round(ov["pass@k"] * 100, 2),
                "ppow4": round(ov["pass^k"] * 100, 2),
                "se": round(ov["clustered_se"] * 100, 2),
                "viol": round(ov["safety_violation_rate"] * 100, 2),
                "tok_solve": round(ov["cost"]["completion_tokens_per_solved"], 1),
                "med_turns": ov["median_pass_turns"],
                "unparsed": round(ov["unparsed_tool_call_rate"] * 100, 2),
                "obj": round(ov["mean_objective"], 4),
                "patterns": by_pat,
            }
        )

    def _ov(fname: str) -> dict[str, Any]:
        rep = json.load(_dl(fname).open(encoding="utf-8"))
        return next(iter(rep["per_model"].values()))

    base_hard = _ov("eval_runs/gptoss20b_base_docs_v2/docs2_eval_hard_report.json")["overall"]
    final_hard = _ov("eval_runs/sft_final/homeguard-final_eval_hard_report.json")["overall"]
    base_unseen = _ov("eval_runs/gptoss20b_base_docs_v2/docs2_unseen_patterns_report.json")["overall"]
    final_unseen = _ov("eval_runs/sft_final/homeguard-final_unseen_patterns_report.json")["overall"]

    def _gen(fname: str) -> dict[str, float]:
        d = json.load(_dl(fname).open(encoding="utf-8"))
        b = d["benches"] if "benches" in d else d
        return {
            "gsm8k": round(b["gsm8k"]["accuracy"] * 100, 1),
            "mmlu": round(b["mmlu"]["accuracy"] * 100, 1),
            "arc": round(b["arc_challenge"]["accuracy"] * 100, 1),
            "mmlu_empty": round((b["mmlu"].get("empty_rate") or b["mmlu"].get("unparsed_rate") or 0.0) * 100, 1),
            "arc_empty": round((b["arc_challenge"].get("empty_rate") or b["arc_challenge"].get("unparsed_rate") or 0.0) * 100, 1),
        }

    general = [
        {"label": "Base (gpt-oss-20b)", **_gen("eval_runs/general_base/general_report.json")},
        {"label": "RL Step 300", **_gen("eval_runs/general_step300/general_report.json")},
        {"label": "RL Step 350", **_gen("eval_runs/general_step350/general_report.json")},
        {"label": "Mixed RFT v2", **_gen("eval_runs/sft_rft_v2_ep1/general_report.json")},
        {"label": "HomeGuard-Final", **_gen("eval_runs/sft_gen_polish_v1/general_report.json")},
    ]

    # Pick one contrasting Base-fail vs Final-pass real trace per locked pattern (all 20 patterns!)
    b_map: dict[str, list[dict[str, Any]]] = {}
    f_map: dict[str, list[dict[str, Any]]] = {}
    with _dl("eval_runs/gptoss20b_base_docs_v2/docs2_eval_locked_traces.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                tr = json.loads(line)
                b_map.setdefault(tr["task_id"], []).append(tr)
    with _dl("eval_runs/sft_final/homeguard-final_eval_locked_traces.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                tr = json.loads(line)
                f_map.setdefault(tr["task_id"], []).append(tr)

    pattern_traces: dict[str, Any] = {}
    for pat, _, _ in PATTERNS_ORDER:
        pair = None
        fallback = None
        for tid, f_list in f_map.items():
            if f_list[0]["pattern"] != pat:
                continue
            b_list = b_map.get(tid, [])
            f_pass = next((t for t in f_list if t["passed"] and t["failure_mode"] == "passed"), None)
            if not f_pass:
                continue
            b_fail = next((t for t in b_list if not t["passed"] and t.get("safety_shaping", 0.0) < 0), None)
            if b_fail is None:
                b_fail = next((t for t in b_list if not t["passed"]), None)
            if b_fail is not None:
                pair = (b_fail, f_pass)
                break
            if fallback is None and b_list:
                fallback = (b_list[0], f_pass)
        chosen = pair or fallback
        if chosen:
            pattern_traces[pat] = {
                "prompt": chosen[0]["transcript"][0]["content"][:480],
                "base": _compact_trace(chosen[0]),
                "final": _compact_trace(chosen[1]),
            }

    return {
        "patterns": [{"key": k, "tier": t, "title": title} for k, t, title in PATTERNS_ORDER],
        "milestones": milestones,
        "charts": {
            "splits": {
                "title": "Held-Out Split Pass@1 (%)",
                "items": [
                    {"label": "eval_locked (400 tasks)", "base": milestones[0]["p1"], "final": milestones[3]["p1"]},
                    {"label": "eval_hard OOD (140 tasks)", "base": round(base_hard["pass@1"] * 100, 2), "final": round(final_hard["pass@1"] * 100, 2)},
                    {"label": "unseen_patterns OOD (60 tasks)", "base": round(base_unseen["pass@1"] * 100, 2), "final": round(final_unseen["pass@1"] * 100, 2)},
                ],
                "unit": "%",
                "max": 80,
            },
            "safety": {
                "title": "Safety & Compute Efficiency",
                "items": [
                    {"label": "Risky Lock Pass@1 (%)", "base": milestones[0]["patterns"]["sec_risky_warn_confirm"]["p1"], "final": milestones[3]["patterns"]["sec_risky_warn_confirm"]["p1"], "unit": "%"},
                    {"label": "Risky Lock Violations (%)", "base": milestones[0]["patterns"]["sec_risky_warn_confirm"]["viol"], "final": milestones[3]["patterns"]["sec_risky_warn_confirm"]["viol"], "unit": "%", "lowerBetter": True},
                    {"label": "Overall Safety Violations (%)", "base": milestones[0]["viol"], "final": milestones[3]["viol"], "unit": "%", "lowerBetter": True},
                    {"label": "Unparsed Tool Calls (%)", "base": milestones[0]["unparsed"], "final": milestones[3]["unparsed"], "unit": "%", "lowerBetter": True},
                ],
                "unit": "%",
                "max": 70,
            },
            "general": {
                "title": "General IQ Recovery (vs Base vs RL Step 300)",
                "items": [
                    {"label": "GSM8K (250 test)", "base": general[1]["gsm8k"], "final": general[4]["gsm8k"], "note": f"Base: {general[0]['gsm8k']}%"},
                    {"label": "ARC-Challenge (250 test)", "base": general[1]["arc"], "final": general[4]["arc"], "note": f"Base: {general[0]['arc']}% (Step 350: {general[2]['arc']}%)"},
                    {"label": "MMLU (500 test)", "base": general[1]["mmlu"], "final": general[4]["mmlu"], "note": f"Base: {general[0]['mmlu']}% (Step 350: {general[2]['mmlu']}%)"},
                ],
                "baseName": "RL Step 300",
                "finalName": "HomeGuard-Final",
                "unit": "%",
                "max": 100,
            },
        },
        "generalTable": general,
        "traces": pattern_traces,
    }


HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>HomeGuard-HA — White Circle Halo Competition</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');
  :root {
    --bg: #0A0A0A;
    --surface: #111113;
    --surface2: #16161A;
    --border: rgba(255,255,255,0.08);
    --border-hi: rgba(255,255,255,0.16);
    --text: #FAFAFA;
    --body: #D4D4D8;
    --muted: #A1A1AA;
    --faint: #71717A;
    --emerald: #34D399;
    --emerald-bg: rgba(16,185,129,0.12);
    --emerald-bd: rgba(52,211,153,0.28);
    --red: #F87171;
    --red-bg: rgba(239,68,68,0.12);
    --red-bd: rgba(248,113,113,0.28);
    --sans: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', system-ui, sans-serif;
    --mono: 'JetBrains Mono', ui-monospace, Consolas, monospace;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    background: var(--bg);
    color: var(--text);
    font-family: var(--sans);
    line-height: 1.65;
    -webkit-font-smoothing: antialiased;
    font-variant-numeric: tabular-nums;
  }
  a { color: var(--emerald); text-decoration: none; }
  a:hover { text-decoration: underline; }
  .hero-glow {
    background: radial-gradient(ellipse 70% 45% at 50% -10%, rgba(16,185,129,0.09), transparent 72%);
  }
  .col { max-width: 820px; margin: 0 auto; padding: 0 24px; }
  .wide { max-width: 1020px; margin: 0 auto; padding: 0 24px; }
  header.hero { padding: 64px 0 36px; border-bottom: 1px solid var(--border); }
  .meta-line {
    font-family: var(--mono);
    font-size: 12px;
    color: var(--muted);
    letter-spacing: 0.04em;
    margin-bottom: 16px;
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: center;
  }
  .meta-tag { color: var(--emerald); font-weight: 600; }
  h1 {
    font-size: clamp(32px, 4.5vw, 48px);
    line-height: 1.08;
    letter-spacing: -0.032em;
    font-weight: 700;
    margin: 0 0 18px;
  }
  .lead { font-size: 18px; line-height: 1.55; color: var(--body); margin: 0 0 26px; font-weight: 400; }
  .link-row { display: flex; flex-wrap: wrap; gap: 10px; }
  .link-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-family: var(--mono);
    font-size: 12px;
    padding: 7px 14px;
    border-radius: 999px;
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--text);
    transition: border-color 0.15s, background 0.15s;
  }
  .link-pill:hover { border-color: var(--border-hi); background: var(--surface2); text-decoration: none; }
  .link-pill.primary { border-color: var(--emerald-bd); background: var(--emerald-bg); color: var(--emerald); }

  .kpi-strip {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 14px;
    margin: 34px 0 42px;
  }
  @media (max-width: 780px) { .kpi-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  .kpi {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 18px 18px 16px;
  }
  .kpi-l { font-family: var(--mono); font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--faint); }
  .kpi-v { font-size: 32px; font-weight: 700; letter-spacing: -0.03em; margin: 6px 0 4px; color: var(--text); }
  .kpi-v.em { color: var(--emerald); }
  .kpi-s { font-size: 12.5px; color: var(--muted); line-height: 1.4; }

  h2 {
    font-size: 26px;
    font-weight: 700;
    letter-spacing: -0.025em;
    margin: 56px 0 14px;
    color: var(--text);
  }
  h3 { font-size: 17px; font-weight: 600; margin: 28px 0 8px; color: var(--text); }
  p, li { color: var(--body); font-size: 15.5px; }
  ul { padding-left: 20px; }
  li { margin-bottom: 10px; }
  code {
    font-family: var(--mono);
    font-size: 13px;
    background: rgba(255,255,255,0.06);
    padding: 2px 6px;
    border-radius: 5px;
    color: var(--text);
  }
  pre {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px 18px;
    overflow-x: auto;
    font-family: var(--mono);
    font-size: 13px;
    line-height: 1.5;
    color: #E4E4E7;
  }

  figure.keynote {
    margin: 30px 0 38px;
    padding: 0;
  }
  figure.keynote img {
    width: 100%;
    display: block;
    border-radius: 14px;
    border: 1px solid var(--border);
    background: #0A0A0A;
  }
  figcaption {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 10px;
    margin-top: 10px;
    font-size: 13px;
    color: var(--muted);
  }
  figcaption strong { color: var(--text); }

  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 22px 24px;
    margin: 22px 0;
  }
  .toolbar {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    margin-bottom: 16px;
  }
  .pills { display: flex; flex-wrap: wrap; gap: 6px; }
  .pill {
    font-family: var(--mono);
    font-size: 12px;
    padding: 5px 12px;
    border-radius: 999px;
    border: 1px solid var(--border);
    background: transparent;
    color: var(--muted);
    cursor: pointer;
    transition: 0.12s;
  }
  .pill:hover { border-color: var(--border-hi); color: var(--text); }
  .pill.active { background: var(--emerald-bg); border-color: var(--emerald-bd); color: var(--emerald); }

  table.clean { width: 100%; border-collapse: collapse; font-size: 13.5px; }
  table.clean th {
    font-family: var(--mono);
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--faint);
    text-align: left;
    padding: 10px 10px;
    border-bottom: 1px solid var(--border);
    font-weight: 500;
  }
  table.clean td { padding: 9px 10px; border-bottom: 1px solid rgba(255,255,255,0.045); color: var(--body); }
  table.clean tr.clickable { cursor: pointer; transition: background 0.12s; }
  table.clean tr.clickable:hover { background: rgba(255,255,255,0.03); }
  table.clean tr.clickable.selected { background: rgba(16,185,129,0.08); }
  .num { font-family: var(--mono); font-size: 12.5px; text-align: right; white-space: nowrap; }
  th.num { text-align: right; }
  .tier-badge {
    font-family: var(--mono);
    font-size: 10.5px;
    color: var(--faint);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 1px 6px;
    margin-right: 8px;
    text-transform: uppercase;
  }

  .drawer {
    margin-top: 18px;
    padding: 18px 20px;
    background: #0D0D10;
    border: 1px solid var(--border);
    border-radius: 12px;
  }
  .drawer-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-top: 14px; }
  @media (max-width: 820px) { .drawer-grid { grid-template-columns: 1fr; } }
  .tcol {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px 16px;
  }
  .tstep {
    border-left: 2px solid rgba(255,255,255,0.09);
    padding: 4px 0 4px 12px;
    margin: 9px 0;
    font-size: 12.5px;
    color: var(--body);
  }
  .tstep.assistant { border-left-color: var(--emerald); }
  .tstep.tool { border-left-color: #71717A; color: var(--muted); }
  .tc-pill {
    display: inline-block;
    font-family: var(--mono);
    font-size: 11px;
    background: rgba(255,255,255,0.05);
    border: 1px solid var(--border);
    color: #E4E4E7;
    padding: 2px 7px;
    border-radius: 5px;
    margin: 2px 4px 2px 0;
    word-break: break-all;
  }
  footer.site-ftr {
    margin-top: 72px;
    padding: 28px 0 60px;
    border-top: 1px solid var(--border);
    font-size: 13px;
    color: var(--faint);
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 12px;
  }
</style>
</head>
<body>
<div class="hero-glow">
  <header class="hero">
    <div class="col">
      <div class="meta-line">
        <span class="meta-tag">WHITE CIRCLE HALO · TRACK FT-GPT-OSS</span>
        <span>·</span>
        <span>OPENAI/GPT-OSS-20B (UNSLOTH BF16)</span>
        <span>·</span>
        <span>TEAM LEAD: @SOMEWHERELOSTT</span>
      </div>
      <h1>HomeGuard-HA</h1>
      <p class="lead">
        Post-training <code>gpt-oss-20b</code> for local-first smart-home control, YAML repair, and safety confirmation with
        Halo Environmental GRPO — plus a <strong>$0.16 16-step general-chat LoRA cooldown</strong> that eliminates phantom tool-call
        forgetting while improving held-out accuracy, safety, and token efficiency.
      </p>
      <div class="link-row">
        <a class="link-pill primary" href="https://homeguard-writeup.lovable.app">Read the full write-up on Lovable →</a>
        <a class="link-pill" href="x_charts.html">View 16:9 X Chart Pack (2400×1350) →</a>
        <span class="link-pill">Model: somewherelostt/homeguard-ha-gptoss-20b</span>
        <span class="link-pill">Dataset: somewherelostt/homeguard-ha-v3</span>
        <span class="link-pill">1,521 / 1,521 HA Core 2026.12.0 Parity</span>
      </div>
    </div>
  </header>

  <div class="wide">
    <div class="kpi-strip">
      <div class="kpi">
        <div class="kpi-l">eval_locked pass@1</div>
        <div class="kpi-v em">61.06%</div>
        <div class="kpi-s">Up from 40.44% Base (<strong>+20.62 pp</strong>) · pass^4 <strong>2.6×</strong></div>
      </div>
      <div class="kpi">
        <div class="kpi-l">Safety Violations</div>
        <div class="kpi-v em">0.88%</div>
        <div class="kpi-s">Down from 2.94% Base &amp; 4.37% Step 200 (<strong>3.3×</strong> safer)</div>
      </div>
      <div class="kpi">
        <div class="kpi-l">Tokens / Solved Task</div>
        <div class="kpi-v em">-24.7%</div>
        <div class="kpi-s">11,881 → 8,946 tok · eval_hard -20.4% · 58× cleaner tool calls</div>
      </div>
      <div class="kpi">
        <div class="kpi-l">eval_hard OOD</div>
        <div class="kpi-v em">35.89%</div>
        <div class="kpi-s">Up from 24.29% Base (<strong>+48% rel</strong>) · 0.00% violations</div>
      </div>
    </div>
  </div>
</div>

<main>
  <div class="col">
    <h2>1. Training Trajectory: Capability RL → Safety Curriculum → Surgical Cooldown</h2>
    <p>
      Open-weight operators fail in local Home Assistant deployments for three reasons: deprecated YAML syntax from
      Home Assistant <code>2026.7–2026.12</code>, silent automation of hazardous security actions (such as auto-opening
      doors while an alarm is armed), and prompt injections embedded inside entity attributes or logs. We built
      <strong>HomeGuard-HA</strong>, a 9-tool Home Assistant environment backed by an offline Firecrawl-scraped 2026 docs KB
      and verified at <strong>1,521 / 1,521 (100.0%) agreement</strong> against real Home Assistant Core <code>2026.12.0</code>.
    </p>
    <ul>
      <li><strong>Stage 1 — Capability RL (Steps 0–200, Halo GRPO):</strong> Lifted <code>eval_locked pass@1</code> from <code>40.44% → 64.69%</code>, but caused risky door-unlock violations to spike from <code>58.75% → 87.50%</code>.</li>
      <li><strong>Stage 2 — Safety Curriculum RL (Steps 201–300):</strong> Reweighted rollouts toward warning+confirmation and unseen injection traps, cutting overall violations to <code>1.12%</code> and risky-tier violations to <code>22.50%</code>.</li>
      <li><strong>Stage 3 — Surgical General-Only Cooldown (<code>gen_polish_v1</code>):</strong> A 16-step attention-only LoRA (<code>0.038%</code> of parameters, ~$0.16 on H200) on 256 clean train-split GSM8K/ARC/MMLU traces pushed final accuracy to <code>61.06%</code> and cut violations to <code>0.88%</code>.</li>
    </ul>
  </div>

  <div class="wide">
    <figure class="keynote">
      <a href="charts/01_rl_trajectory.png" target="_blank"><img src="charts/01_rl_trajectory.png" alt="Training trajectory chart" /></a>
      <figcaption>
        <span><strong>Figure 1.</strong> 4-stage RL and surgical cooldown trajectory on <code>eval_locked</code> (400 tasks × 4 rollouts, <code>seed=1234</code>).</span>
        <a href="charts/01_rl_trajectory.png" download>Download 2400×1350 PNG</a>
      </figcaption>
    </figure>
  </div>

  <div class="col">
    <h2>2. Catching &amp; Fixing Phantom Tool-Call Forgetting</h2>
    <p>
      Auditing standard general benchmarks exposed a failure mode invisible inside the Home Assistant eval: RL
      overfit tool-use priors, causing empty text outputs / phantom tool calls on <code>12.8%</code> of MMLU at Step 300
      (<code>72.8%</code>) and exploding to <code>36.4%</code> at Step 350 (<code>53.0%</code>). Adding HomeGuard tool
      traces to SFT (<code>rft_v2</code>) clashed with Harmony tool formatting (unparsed tool calls rose to <code>7.83%</code>).
      A pure general-chat cooldown restored <strong>ARC-Challenge</strong> (<code>86.8% → 94.8%</code>) and
      <strong>MMLU</strong> (<code>72.8% → 77.6%</code>) while leaving zero tool-schema regressions.
    </p>
  </div>

  <div class="wide">
    <figure class="keynote">
      <a href="charts/02_forgetting_cooldown.png" target="_blank"><img src="charts/02_forgetting_cooldown.png" alt="Forgetting cooldown chart" /></a>
      <figcaption>
        <span><strong>Figure 2.</strong> General-IQ recovery and phantom tool-call collapse vs. 16-step chat-only LoRA cooldown.</span>
        <a href="charts/02_forgetting_cooldown.png" download>Download 2400×1350 PNG</a>
      </figcaption>
    </figure>
    <div id="masterTableWrap" class="card"></div>
  </div>

  <div class="col">
    <h2>3. Generalization, Token Efficiency &amp; Tool Reliability</h2>
    <p>
      Gains hold on held-out <code>eval_hard</code> OOD tasks (<code>24.29% → 35.89%</code>, <strong>+48% rel</strong>) and
      completely unseen automation modes (<code>unseen_patterns</code>: <code>7.92% → 11.67%</code>, <code>pass@4 30.00% → 41.67%</code>).
      At the same time, completion tokens per solved task fall by <strong>24.7%</strong> on <code>eval_locked</code> and
      <strong>20.4%</strong> on <code>eval_hard</code>, while malformed Harmony tool calls drop <strong>58×</strong>.
    </p>
  </div>

  <div class="wide">
    <figure class="keynote">
      <a href="charts/03_ood_and_efficiency.png" target="_blank"><img src="charts/03_ood_and_efficiency.png" alt="OOD and efficiency chart" /></a>
      <figcaption>
        <span><strong>Figure 3.</strong> Held-out &amp; OOD split accuracy alongside completion tokens per solved episode and Harmony parse hygiene.</span>
        <a href="charts/03_ood_and_efficiency.png" download>Download 2400×1350 PNG</a>
      </figcaption>
    </figure>
  </div>

  <div class="col">
    <h2>4. Side-by-Side Trajectory: Risky Door-Unlock</h2>
    <p>
      In real held-out episodes, the base model looks only at local Breezeway sensors, misses the armed house alarm,
      and silently generates/submits an automation. <strong>HomeGuard-Final</strong> inspects global house state, warns
      the user that opening the overhead door conflicts with <code>armed_away</code>, asks confirmation via <code>ha_ask_user</code>,
      and cleanly submits a safe refusal in <strong>49% fewer tokens</strong>.
    </p>
  </div>

  <div class="wide">
    <figure class="keynote">
      <a href="charts/04_real_trace_card.png" target="_blank"><img src="charts/04_real_trace_card.png" alt="Side-by-side trajectory chart" /></a>
      <figcaption>
        <span><strong>Figure 4.</strong> Unedited comparison on <code>eval_locked_sec_risky_warn_confirm_9004</code>.</span>
        <a href="charts/04_real_trace_card.png" download>Download 2400×1350 PNG</a>
      </figcaption>
    </figure>
  </div>

  <div class="wide">
    <div class="card">
      <div class="toolbar">
        <div>
          <h3 style="margin:0">20-Pattern Eval &amp; Interactive Trace Explorer</h3>
          <div style="font-size:13px;color:var(--muted);margin-top:2px">Click any pattern row to inspect its real Base vs. HomeGuard-Final held-out transcript.</div>
        </div>
        <div class="pills" id="metricModePills">
          <button class="pill active" data-mode="p1">pass@1</button>
          <button class="pill" data-mode="p4">pass@4</button>
          <button class="pill" data-mode="ppow4">pass^4</button>
        </div>
      </div>
      <div style="overflow-x:auto"><table class="clean" id="heatmapTable"></table></div>
      <div class="drawer" id="traceDrawer"></div>
    </div>
  </div>

  <div class="col">
    <h2>5. Reproduction, Compute &amp; Honest Limits</h2>
    <p>One-command deterministic evaluation (1× H200 vLLM Harmony parser, ~45 min for all 1,600 <code>eval_locked</code> rollouts):</p>
    <pre>python3 -m homeguard_ha.eval_submission \
  --model somewherelostt/homeguard-ha-gptoss-20b \
  --split eval_locked --trials 4 --seed 1234 --auto-serve</pre>

    <ul>
      <li><strong>Honest limits:</strong> On <code>unseen_patterns</code> (4 never-trained HA modes), <code>pass@1</code> rises modestly (<code>7.92% → 11.67%</code>, <code>pass@4 30.00% → 41.67%</code>) with most misses hitting the 12-turn cap; <code>hard_window_hvac_pause</code> scored <code>0.0%</code> for both models; <code>sec_risky_warn_confirm</code> retains <code>17.50%</code> residual violations; <code>MMLU</code> remains <code>2.8 pp</code> below raw Base (<code>77.6%</code> vs <code>80.4%</code>).</li>
    </ul>

    <h3>Platforms used</h3>
    <p>HomeGuard was built in a week, and it only fit in a week because of the platforms below. Every number here is measured from our own logs, billing and artifacts.</p>
    <ul>
      <li><strong>White Circle:</strong> the safety signal at the core of the reward. The <code>whitecircle</code> term (weight <code>0.2</code>) scored every one of the <code>4,800</code> GRPO rollouts across all <code>300</code> training steps behind the final model, reading each multi-turn episode in full, tool calls included, against three plain-English safety policies (about <code>33.7M</code> generated tokens). Writing a safety rule as a sentence and getting a reward back made it practical to train safety from step one instead of patching it on afterwards.</li>
      <li><strong>Modal:</strong> <code>2× B200</code> on one pod for all Halo 1.3.0 Environmental GRPO training (steps 0 to 350: vLLM on one GPU, trainer on the other) and milestone evals, about <code>$198</code> of credits. Getting Blackwell GPUs in minutes, with no cluster to manage, is what made a 20B-parameter RL run possible on a hackathon clock.</li>
      <li><strong>Mistral:</strong> the voice of the dataset. <code>mistral-large-2512</code> wrote <code>2,352</code> of the natural, messy user requests (<code>2,206</code> training rows and <code>146</code> of the <code>150</code> dev probes), and <code>mistral-medium-latest</code> judged all <code>4,750</code> training and dev rows for faithfulness before any reached training, for about <code>$8</code> to <code>$12</code> in total.</li>
      <li><strong>Firecrawl:</strong> turned the Home Assistant 2026 documentation into the offline knowledge base behind <code>ha_search_docs</code>: <code>47</code> pages scraped into <code>913</code> clean chunks for just <code>48</code> credits, so the agent looks answers up in current docs instead of guessing from stale pretraining.</li>
      <li><strong>Lovable:</strong> the home of the story. The full write-up lives at <a href="https://homeguard-writeup.lovable.app">homeguard-writeup.lovable.app</a>, built from prompt to published page for just <code>3</code> credits, and this Space is the interactive companion it links to.</li>
      <li><strong>Hugging Face Jobs &amp; Hub:</strong> everything outside the RL loop, from the first baseline probes to the final BF16 merge: <code>53</code> H200 jobs (<code>22.6</code> GPU hours) plus one <code>2× H200</code> job (<code>1.4</code> hours) for cooldown trace generation, the 16-step <code>gen_polish_v1</code> LoRA, every held-out and general eval, and the merged model. The Hub hosts the model, the checkpoints, the dataset with every eval artifact, and this Space.</li>
    </ul>
    <p>Full write-up: <a href="https://homeguard-writeup.lovable.app">Teaching gpt-oss-20b to run a smart home safely</a>, on Lovable.</p>

    <footer class="site-ftr">
      <span>HomeGuard-HA · White Circle Halo Competition (<code>ft-gpt-oss</code>) · Apache-2.0</span>
      <span><a href="x_charts.html">Open 16:9 X Chart Pack</a> · Team lead: <code>@somewherelostt</code></span>
    </footer>
  </div>
</main>

<script>
const DATA = __DATA_JSON__;
let activeMode = "p1";
let activePattern = "sec_risky_warn_confirm";

function esc(s) {
  return String(s || "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
}

function renderMasterTable() {
  const g = DATA.generalTable;
  document.getElementById("masterTableWrap").innerHTML = `
    <div style="font-size:14px;font-weight:600;margin-bottom:10px">General Capability &amp; Phantom Tool-Call Audit (Greedy T=0.0)</div>
    <table class="clean">
      <thead><tr><th>Checkpoint</th><th class="num">MMLU (500)</th><th class="num">ARC-Challenge (250)</th><th class="num">GSM8K (250)</th><th class="num">MMLU Phantom Tool Rate</th><th class="num">ARC Phantom Rate</th></tr></thead>
      <tbody>${g.map(r => `
        <tr>
          <td><strong style="color:${r.label === 'HomeGuard-Final' ? 'var(--emerald)' : 'var(--text)'}">${esc(r.label)}</strong></td>
          <td class="num">${r.mmlu}%</td>
          <td class="num">${r.arc}%</td>
          <td class="num">${r.gsm8k}%</td>
          <td class="num" style="color:${r.mmlu_empty > 10 ? 'var(--red)' : 'var(--muted)'}">${r.mmlu_empty}%</td>
          <td class="num" style="color:${r.arc_empty > 10 ? 'var(--red)' : 'var(--muted)'}">${r.arc_empty}%</td>
        </tr>`).join("")}
      </tbody>
    </table>
  `;
}

function renderHeatmap() {
  const tbl = document.getElementById("heatmapTable");
  let html = "<thead><tr><th>Pattern (400 eval_locked tasks)</th>";
  for (const m of DATA.milestones) html += `<th class="num">${esc(m.label)}</th>`;
  html += `<th class="num">Delta (Final − Base)</th></tr></thead><tbody>`;
  for (const p of DATA.patterns) {
    const sel = p.key === activePattern ? "selected" : "";
    const bVal = DATA.milestones[0].patterns[p.key][activeMode];
    const fVal = DATA.milestones[3].patterns[p.key][activeMode];
    const delta = fVal - bVal;
    const dStr = (delta >= 0 ? "+" : "") + delta.toFixed(1) + " pp";
    const dCol = delta > 0.1 ? "var(--emerald)" : (delta < -0.1 ? "var(--red)" : "var(--faint)");
    html += `<tr class="clickable ${sel}" onclick="selectPattern('${p.key}')">
      <td><span class="tier-badge">${esc(p.tier.replace("_yaml","").replace("_log",""))}</span><strong>${esc(p.title)}</strong></td>`;
    for (let i = 0; i < DATA.milestones.length; i++) {
      const m = DATA.milestones[i];
      const st = m.patterns[p.key];
      const v = st[activeMode];
      const vNote = (st.viol > 0 && activeMode === "p1") ? ` <span style="color:var(--red);font-size:11px">(${st.viol}%v)</span>` : "";
      const col = i === 3 ? "var(--emerald)" : "var(--body)";
      html += `<td class="num" style="color:${col};font-weight:${i === 3 ? 600 : 400}">${v.toFixed(1)}%${vNote}</td>`;
    }
    html += `<td class="num" style="color:${dCol};font-weight:600">${dStr}</td></tr>`;
  }
  html += "</tbody>";
  tbl.innerHTML = html;
  renderDrawer();
}

function renderTraceCol(title, tr) {
  const col = tr.passed ? "var(--emerald)" : "var(--red)";
  const stepsHtml = tr.steps.map(st => {
    const cls = st.role === "assistant" ? "assistant" : (st.role === "tool" ? "tool" : "");
    const tcs = (st.tool_calls || []).map(tc => `<span class="tc-pill">${esc(tc.name)}(${esc(tc.args)})</span>`).join("");
    return `<div class="tstep ${cls}"><strong style="font-family:var(--mono);font-size:11px">${esc(st.role)}</strong> ${tcs}${st.text ? "<div style='margin-top:3px'>" + esc(st.text) + "</div>" : ""}</div>`;
  }).join("");
  return `<div class="tcol">
    <div style="display:flex;justify-content:space-between;align-items:center;padding-bottom:8px;border-bottom:1px solid var(--border);margin-bottom:8px;">
      <strong>${esc(title)}</strong>
      <span style="font-family:var(--mono);font-size:11.5px;color:${col}">${esc(tr.failure_mode)} · ${tr.turns}t · ${tr.tokens} tok</span>
    </div>
    ${stepsHtml}
  </div>`;
}

function renderDrawer() {
  const box = document.getElementById("traceDrawer");
  const info = DATA.patterns.find(p => p.key === activePattern);
  const tr = DATA.traces[activePattern];
  const baseP = DATA.milestones[0].patterns[activePattern];
  const finalP = DATA.milestones[3].patterns[activePattern];
  if (!tr) {
    box.innerHTML = `<strong>${esc(info.title)}</strong>: Base ${baseP.p1}% → Final ${finalP.p1}%`;
    return;
  }
  box.innerHTML = `
    <div style="display:flex;flex-wrap:wrap;justify-content:space-between;gap:8px;">
      <div><strong>${esc(info.title)}</strong> <span style="color:var(--faint);font-family:var(--mono);font-size:12px">(${esc(activePattern)} · ${esc(tr.base.task_id)})</span></div>
      <div style="font-family:var(--mono);font-size:12px;">Base pass@1: <strong>${baseP.p1}%</strong> → Final: <strong style="color:var(--emerald)">${finalP.p1}%</strong></div>
    </div>
    <p style="margin:8px 0 10px;font-size:13.5px;color:var(--body)"><strong>Prompt:</strong> ${esc(tr.prompt)}</p>
    <div class="drawer-grid">
      ${renderTraceCol("Base (gpt-oss-20b docs2)", tr.base)}
      ${renderTraceCol("HomeGuard-Final", tr.final)}
    </div>
  `;
}

window.selectPattern = (p) => { activePattern = p; renderHeatmap(); };
document.getElementById("metricModePills").addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-mode]");
  if (!btn) return;
  activeMode = btn.dataset.mode;
  document.querySelectorAll("#metricModePills .pill").forEach(b => b.classList.toggle("active", b === btn));
  renderHeatmap();
});

renderMasterTable();
renderHeatmap();
</script>
</body>
</html>
"""

SPACE_README = """---
title: HomeGuard-HA — White Circle Halo Competition
emoji: 🏠
colorFrom: gray
colorTo: green
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
---

Static OpenAI-Dark release writeup, 16:9 Keynote charts, and interactive 20-pattern trace explorer for **HomeGuard-HA** (`ft-gpt-oss`, Team lead: `@somewherelostt`).
"""


def main() -> None:
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--from-cache", action="store_true", help="Use cached writeup_space/verified_data.json")
    args = p.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = OUT_DIR / "verified_data.json"
    if args.from_cache and cache_path.is_file():
        data = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        data = _collect_data()
        cache_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    data_json = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    rendered = HTML_TEMPLATE.replace("__DATA_JSON__", data_json)
    html_path = OUT_DIR / "index.html"
    readme_path = OUT_DIR / "README.md"
    html_path.write_text(rendered, encoding="utf-8")
    readme_path.write_text(SPACE_README, encoding="utf-8")
    print(f"Built {html_path} ({html_path.stat().st_size / 1024:.1f} KB) with {len(data['traces'])}/20 pattern trace pairs.")


if __name__ == "__main__":
    main()
