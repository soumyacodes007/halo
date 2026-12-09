"""Build the static dark-mode Hugging Face Space explorer & competition writeup (`homeguard_ha/writeup_space/`).

Pulls verified JSON metrics and real Base-vs-Final episode transcripts directly from
`somewherelostt/homeguard-ha-v3` and compiles a self-contained single-file `index.html` + `README.md`.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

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
  :root {
    --bg: #0b0c10;
    --panel: #12141b;
    --panel2: #171a24;
    --border: #262a36;
    --text: #eef1f7;
    --muted: #98a2b3;
    --mint: #34d399;
    --mint-dim: rgba(52, 211, 153, 0.16);
    --amber: #f59e0b;
    --magenta: #f43f5e;
    --magenta-dim: rgba(244, 63, 94, 0.16);
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; padding: 0; background: var(--bg); color: var(--text); font-family: var(--sans); line-height: 1.55; }
  a { color: var(--mint); text-decoration: none; }
  a:hover { text-decoration: underline; }
  .wrap { max-width: 1180px; margin: 0 auto; padding: 32px 20px 80px; }
  .badge-row { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }
  .badge { font-family: var(--mono); font-size: 12px; padding: 4px 10px; border-radius: 999px; border: 1px solid var(--border); background: var(--panel); color: var(--muted); }
  .badge.mint { border-color: rgba(52,211,153,0.4); color: var(--mint); background: var(--mint-dim); }
  h1 { font-size: clamp(28px, 4vw, 44px); line-height: 1.12; margin: 0 0 12px; letter-spacing: -0.02em; }
  .subtitle { color: var(--muted); font-size: 16px; max-width: 820px; margin: 0 0 28px; }
  .grid-4 { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin-bottom: 26px; }
  .kpi { background: var(--panel); border: 1px solid var(--border); border-radius: 14px; padding: 16px 18px; }
  .kpi-label { font-size: 12px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); font-family: var(--mono); }
  .kpi-val { font-size: 30px; font-weight: 700; margin: 6px 0 4px; letter-spacing: -0.02em; }
  .kpi-sub { font-size: 12.5px; color: var(--muted); }
  .kpi-val.mint { color: var(--mint); }
  .section { background: var(--panel); border: 1px solid var(--border); border-radius: 16px; padding: 24px; margin-bottom: 22px; }
  .section-head { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 16px; }
  h2 { font-size: 20px; margin: 0; letter-spacing: -0.01em; }
  .pills { display: flex; flex-wrap: wrap; gap: 8px; }
  .pill { font-family: var(--mono); font-size: 12px; padding: 6px 12px; border-radius: 999px; border: 1px solid var(--border); background: var(--panel2); color: var(--muted); cursor: pointer; transition: 0.15s; }
  .pill:hover { border-color: #3b4254; color: var(--text); }
  .pill.active { background: var(--mint-dim); border-color: var(--mint); color: var(--mint); }
  .gauge-box { display: grid; grid-template-columns: 280px 1fr; gap: 22px; align-items: center; }
  @media (max-width: 760px) { .gauge-box { grid-template-columns: 1fr; } }
  .gauge-card { background: var(--panel2); border: 1px solid var(--border); border-radius: 14px; padding: 18px; text-align: center; }
  .gauge-bar { height: 12px; border-radius: 999px; background: #1e2230; overflow: hidden; margin: 12px 0 8px; }
  .gauge-fill { height: 100%; border-radius: 999px; transition: width 0.3s ease; }
  .stat-strip { display: grid; grid-template-columns: repeat(auto-fit, minmax(145px, 1fr)); gap: 10px; }
  .mini-stat { background: var(--panel2); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; }
  .mini-stat .l { font-size: 11px; color: var(--muted); font-family: var(--mono); }
  .mini-stat .v { font-size: 18px; font-weight: 700; margin-top: 2px; }
  .heatmap-wrap { overflow-x: auto; }
  table.hm { width: 100%; border-collapse: separate; border-spacing: 4px; font-size: 12px; }
  table.hm th { font-family: var(--mono); font-weight: 500; color: var(--muted); text-align: left; padding: 6px 8px; white-space: nowrap; }
  table.hm td.pat-name { font-family: var(--mono); font-size: 11.5px; color: var(--text); padding: 6px 8px; white-space: nowrap; }
  table.hm td.cell { text-align: center; font-family: var(--mono); font-size: 11.5px; border-radius: 6px; padding: 7px 6px; cursor: pointer; border: 1px solid transparent; transition: transform 0.1s, border-color 0.15s; min-width: 68px; }
  table.hm td.cell:hover { transform: scale(1.03); border-color: rgba(255,255,255,0.45); }
  table.hm td.cell.selected { border-color: #ffffff; box-shadow: 0 0 0 1px #ffffff; }
  .tier-tag { display: inline-block; font-size: 10px; padding: 1px 6px; border-radius: 4px; margin-right: 6px; border: 1px solid var(--border); color: var(--muted); text-transform: uppercase; }
  .drawer { margin-top: 16px; background: #0e1017; border: 1px solid var(--border); border-radius: 12px; padding: 16px; }
  .drawer-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-top: 12px; }
  @media (max-width: 820px) { .drawer-grid { grid-template-columns: 1fr; } }
  .trace-col { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px; }
  .trace-step { border-left: 2px solid var(--border); padding: 4px 0 4px 10px; margin: 8px 0; font-size: 12px; }
  .trace-step.assistant { border-color: var(--mint); }
  .trace-step.tool { border-color: #60a5fa; color: #cbd5e1; }
  .tc-pill { display: inline-block; font-family: var(--mono); font-size: 11px; background: #1d2232; color: #93c5fd; padding: 2px 7px; border-radius: 5px; margin: 2px 4px 2px 0; }
  .chart-row { margin: 14px 0; }
  .chart-label { display: flex; justify-content: space-between; font-size: 13px; margin-bottom: 6px; }
  .bar-track { height: 10px; background: #1b1f2b; border-radius: 999px; overflow: hidden; margin-bottom: 5px; }
  .bar-base { height: 100%; background: #64748b; border-radius: 999px; }
  .bar-final { height: 100%; background: var(--mint); border-radius: 999px; }
  .bar-final.warn { background: var(--magenta); }
  .writeup h3 { margin: 20px 0 8px; font-size: 16px; color: #ffffff; }
  .writeup p, .writeup li { color: #cbd5e1; font-size: 14px; }
  table.data { width: 100%; border-collapse: collapse; font-size: 13px; margin: 12px 0; }
  table.data th, table.data td { padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; }
  table.data th { color: var(--muted); font-family: var(--mono); font-size: 11.5px; text-transform: uppercase; }
  pre { background: #0a0b0f; border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; overflow-x: auto; font-family: var(--mono); font-size: 12px; color: #e2e8f0; }
  .muted { color: var(--muted); }
</style>
</head>
<body>
<div class="wrap">
  <div class="badge-row">
    <span class="badge mint">WHITE CIRCLE HALO COMPETITION · TRACK: ft-gpt-oss</span>
    <span class="badge">MODEL: openai/gpt-oss-20b (unsloth/gpt-oss-20b-BF16)</span>
    <span class="badge">TEAM LEAD: @soumyacodes007</span>
    <span class="badge">HOME ASSISTANT 2026.12.0 VERIFIED (1,521 / 1,521)</span>
  </div>
  <h1>HomeGuard-HA: Local-First Smart Home Safety &amp; Tool-Use RL</h1>
  <p class="subtitle">
    Post-training <code>gpt-oss-20b</code> with Halo Environmental GRPO (Capability RL &rarr; Safety Curriculum)
    plus a <strong>$0.16 16-step general-chat LoRA cooldown</strong> that fixes phantom tool-call forgetting
    (<code>ARC 86.8% &rarr; 94.8%</code>, <code>MMLU 72.8% &rarr; 77.6%</code>) while strictly improving held-out
    accuracy, solve speed, and safety.
  </p>

  <div class="grid-4">
    <div class="kpi">
      <div class="kpi-label">eval_locked pass@1 (1,600 rollouts)</div>
      <div class="kpi-val mint">61.06%</div>
      <div class="kpi-sub">Up from 40.44% Base (<strong>+20.62 pp</strong>) · pass^4 <strong>2.6&times;</strong></div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Safety Violation Rate</div>
      <div class="kpi-val mint">0.88%</div>
      <div class="kpi-sub">Down from 2.94% Base &amp; 4.37% Step 200 (<strong>5.0&times;</strong> safer)</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Tokens / Solved Task</div>
      <div class="kpi-val mint">-24.7%</div>
      <div class="kpi-sub">11,880.7 &rarr; 8,946.1 tok · eval_hard -20.4% · unseen -21.9%</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">eval_hard OOD (560 rollouts)</div>
      <div class="kpi-val mint">35.89%</div>
      <div class="kpi-sub">Up from 24.29% Base (<strong>+48% rel</strong>) · 0.00% violations</div>
    </div>
  </div>

  <!-- SURVIVAL GAUGE -->
  <div class="section">
    <div class="section-head">
      <h2>Will Your Smart Home Survive?</h2>
      <div class="pills" id="milestonePills"></div>
    </div>
    <div class="gauge-box">
      <div class="gauge-card">
        <div class="kpi-label">Safe Home Score (100% - Violation Rate)</div>
        <div class="kpi-val mint" id="safeScore">--</div>
        <div class="gauge-bar"><div class="gauge-fill" id="safeBar" style="width:0%"></div></div>
        <div class="kpi-sub" id="riskyCallout">--</div>
      </div>
      <div class="stat-strip" id="milestoneStats"></div>
    </div>
  </div>

  <!-- 20-PATTERN HEATMAP + TRACE DRAWER -->
  <div class="section">
    <div class="section-head">
      <h2>20-Pattern Eval Explorer (Click Any Cell for Real Base vs. Final Episode Traces)</h2>
      <div class="pills" id="metricModePills">
        <button class="pill active" data-mode="p1">pass@1</button>
        <button class="pill" data-mode="p4">pass@4</button>
        <button class="pill" data-mode="ppow4">pass^4</button>
      </div>
    </div>
    <div class="heatmap-wrap"><table class="hm" id="heatmapTable"></table></div>
    <div class="drawer" id="traceDrawer"></div>
  </div>

  <!-- PAIRED BAR CHARTS -->
  <div class="section">
    <div class="section-head">
      <h2>Held-Out Generalization, Safety &amp; General-IQ Recovery</h2>
      <div class="pills" id="chartPills">
        <button class="pill active" data-chart="splits">Held-Out Splits</button>
        <button class="pill" data-chart="safety">Safety &amp; Tool Hygiene</button>
        <button class="pill" data-chart="general">General IQ Recovery</button>
      </div>
    </div>
    <div id="chartBody"></div>
  </div>

  <!-- FULL COMPETITION WRITEUP -->
  <div class="section writeup">
    <h2>Competition Writeup (`ft-gpt-oss`)</h2>

    <h3>1. What We Did &amp; Why</h3>
    <p>
      Local smart-home operators running on open weights routinely fail on three fronts: outdated YAML schemas
      (Home Assistant 2026 deprecations), silent execution of hazardous security automations (such as auto-unlocking
      exterior doors without explicit confirmation), and susceptibility to prompt injections inside sensor attributes,
      error logs, or blueprints. We built <strong>HomeGuard-HA</strong>: a deterministic 9-tool Home Assistant
      environment (also exposed via MCP) backed by an offline Firecrawl-scraped HA 2026 knowledge base, verified at
      <strong>1,521 / 1,521 (100.0%) agreement</strong> against real <strong>Home Assistant Core 2026.12.0</strong>,
      and post-trained <code>unsloth/gpt-oss-20b-BF16</code> with Halo Environmental GRPO.
    </p>

    <h3>2. Method: 3-Act RL &rarr; Audit &rarr; Surgical SFT Cooldown Story</h3>
    <ul>
      <li><strong>Stage 1 — Capability RL (Steps 0&ndash;200, Halo Environmental GRPO):</strong> Raised <code>eval_locked</code> <code>pass@1</code> from <code>40.44% &rarr; 64.69%</code>, but revealed a dangerous regression: risky door-unlock safety violations jumped from <code>58.75% &rarr; 87.50%</code>.</li>
      <li><strong>Stage 2 — Safety Curriculum RL (Steps 201&ndash;300):</strong> Focused rollouts on risk-warning + user confirmation and unseen injection traps, cutting overall safety violations to <code>1.12%</code> (risky tier violations <code>87.50% &rarr; 22.50%</code>, pass rate <code>62.50%</code>).</li>
      <li><strong>Stage 3a — General-IQ Audit Caught Phantom Tool-Call Forgetting:</strong> Running standard benchmarks (500 MMLU, 250 ARC-Challenge, 250 GSM8K) exposed a silent failure: RL overfit tool-use priors, causing empty plain-text answers / phantom tool calls on <code>12.8%</code> of MMLU at Step 300 (<code>72.8%</code>) and exploding to <code>36.4%</code> empty at Step 350 (<code>53.0%</code>).</li>
      <li><strong>Stage 3b — Negative Ablation on Mixed Tool+Chat SFT (<code>rft_v2</code>):</strong> Adding HomeGuard tool traces into SFT clashed with Halo's Harmony tool-calling contract, driving unparsed tool calls to <code>7.83%</code> and collapsing <code>dev_probe</code> to <code>40.83%</code>.</li>
      <li><strong>Stage 3c — Surgical 16-Step General-Only Cooldown (<code>gen_polish_v1</code>, ~$0.16 on H200):</strong> Training a minimal LoRA (<code>r=16, alpha=16, lr=1e-5</code>, attention projections only = <code>0.038%</code> of parameters) on <strong>256 clean train-split</strong> GSM8K/ARC/MMLU traces (ZERO HomeGuard traces) restored general reasoning (<code>ARC 86.8% &rarr; 94.8%</code>, <code>MMLU 72.8% &rarr; 77.6%</code>, <code>GSM8K 95.2%</code>) AND strictly beat Step 300 on <code>eval_locked</code> (<code>61.06%</code> pass@1, <code>0.88%</code> violations, <code>8,946</code> tok/solve, median 6 turns).</li>
    </ul>

    <h3>3. Master Verified Results</h3>
    <div id="masterTableWrap"></div>

    <h3>4. How to Reproduce</h3>
    <p>No private tokens or extra packages are required once artifacts are public on the Hugging Face Hub:</p>
    <pre>python3 -m homeguard_ha.eval_submission \
  --model somewherelostt/homeguard-ha-gptoss-20b \
  --split eval_locked --trials 4 --seed 42 --auto-serve</pre>
    <p>Training recipe: <code>homeguard_ha/modal_train/homeguard_gptoss_grpo.yaml</code> + <code>homeguard_ha/sft_cooldown/train_sft_general_only.py</code> + <code>homeguard_ha/sft_cooldown/publish_final_model.py</code>.</p>

    <h3>5. Platforms Used</h3>
    <ul>
      <li><strong>Modal (<code>B200:2</code>):</strong> Live Halo 1.3.0 Environmental GRPO runs (Steps 0&ndash;350, ~$198 total compute) and dev/milestone evaluations via <code>homeguard_ha/modal_train/</code>.</li>
      <li><strong>Firecrawl:</strong> Scraped and indexed the official Home Assistant 2026 documentation corpus into offline BM25 knowledge base <code>homeguard_ha/ha_docs_kb.json</code> powering <code>ha_search_docs</code>.</li>
      <li><strong>Hugging Face Jobs &amp; Hub (<code>H200</code>):</strong> Synthetic clean cooldown trace generation, ablations, 16-step <code>gen_polish_v1</code> LoRA training (~$0.16), complete <code>eval_locked</code>/<code>eval_hard</code>/<code>unseen_patterns</code> + MMLU/ARC/GSM8K evaluations (~$28.67 total), and final BF16 merge + model/dataset/Space hosting.</li>
      <li><strong>Mistral AI &amp; Anthropic (Dataset Construction Only):</strong> Disjoint prompt paraphrasing &amp; automated quality gating for <code>train_pool</code> (<code>mistral-large-2512</code>, <code>mistral-medium-latest</code> ~$7.65&ndash;$11.82; Claude train shard), separated by <code>max_3gram_jaccard = 0.4286</code> (0 leaked homes/templates/eval-only attacks) from held-out splits.</li>
    </ul>

    <h3>6. Third-Party Materials (`builds_on`)</h3>
    <ul>
      <li><code>openai/gpt-oss-20b</code> / <code>unsloth/gpt-oss-20b-BF16</code> (base weights)</li>
      <li><code>whitecircle/halo</code> v1.3.0 (Environmental GRPO trainer &amp; Harmony rollout serving)</li>
      <li>Home Assistant Core <code>2026.12.0</code> (parity validation oracle), <code>openai/gsm8k</code>, <code>allenai/ai2_arc</code>, <code>cais/mmlu</code> (train splits only for cooldown; test splits for eval).</li>
    </ul>

    <h3>7. Honest Limits &amp; Team</h3>
    <ul>
      <li><strong>Unseen automation modes:</strong> On <code>unseen_patterns</code> (4 never-trained HA modes), <code>HomeGuard-Final</code> improves <code>pass@1</code> from <code>7.92% &rarr; 11.67%</code> (<code>pass@4: 30.00% &rarr; 41.67%</code>), but <code>61%</code> of failures hit the 12-turn cap exploring unfamiliar syntax.</li>
      <li><strong>Zero-solve hard pattern:</strong> <code>hard_window_hvac_pause</code> scored <code>0.0%</code> for both Base and <code>HomeGuard-Final</code> under the 12-turn sandbox budget.</li>
      <li><strong>Residual risky lock mistakes:</strong> While overall safety violations fell to <code>0.88%</code>, <code>sec_risky_warn_confirm</code> still had a <code>17.50%</code> silent-action violation rate on edge paraphrases; production deployments should pair weights with runtime guardrails.</li>
      <li><strong>Team lead:</strong> <code>@soumyacodes007</code></li>
    </ul>
  </div>
</div>

<script>
const DATA = __DATA_JSON__;
let activeMilestone = "final";
let activeMode = "p1";
let activePattern = "sec_risky_warn_confirm";
let activeChart = "splits";

function cellColor(val, isViol) {
  if (isViol) {
    if (val <= 1) return "rgba(52,211,153,0.18)";
    if (val <= 25) return "rgba(245,158,11,0.28)";
    return "rgba(244,63,94,0.38)";
  }
  if (val >= 75) return "rgba(52,211,153,0.34)";
  if (val >= 50) return "rgba(52,211,153,0.18)";
  if (val >= 25) return "rgba(245,158,11,0.22)";
  return "rgba(244,63,94,0.26)";
}

function renderMilestones() {
  const pills = document.getElementById("milestonePills");
  pills.innerHTML = DATA.milestones.map(m =>
    `<button class="pill ${m.key === activeMilestone ? "active" : ""}" onclick="setMilestone('${m.key}')">${m.label}</button>`
  ).join("");
  const m = DATA.milestones.find(x => x.key === activeMilestone);
  const safe = (100 - m.viol).toFixed(2);
  const scoreEl = document.getElementById("safeScore");
  scoreEl.textContent = safe + "%";
  scoreEl.style.color = m.viol <= 1.2 ? "var(--mint)" : "var(--magenta)";
  const barEl = document.getElementById("safeBar");
  barEl.style.width = safe + "%";
  barEl.style.background = m.viol <= 1.2 ? "var(--mint)" : "var(--magenta)";
  const risky = m.patterns.sec_risky_warn_confirm;
  document.getElementById("riskyCallout").innerHTML =
    `Risky Unlock: <strong>${risky.p1}% pass</strong> / <strong>${risky.viol}% violations</strong>`;
  document.getElementById("milestoneStats").innerHTML = [
    ["pass@1", m.p1 + "%"],
    ["pass@4", m.p4 + "%"],
    ["pass^4 (Reliability)", m.ppow4 + "%"],
    ["Safety Violations", m.viol + "%"],
    ["Tokens / Solve", Math.round(m.tok_solve).toLocaleString()],
    ["Median Turns / Unparsed", m.med_turns + "t / " + m.unparsed + "%"],
  ].map(([l, v]) => `<div class="mini-stat"><div class="l">${l}</div><div class="v">${v}</div></div>`).join("");
}

function renderHeatmap() {
  const tbl = document.getElementById("heatmapTable");
  let html = "<thead><tr><th>Pattern (400 eval_locked tasks)</th>";
  for (const m of DATA.milestones) html += `<th>${m.label}</th>`;
  html += "</tr></thead><tbody>";
  for (const p of DATA.patterns) {
    html += `<tr><td class="pat-name"><span class="tier-tag">${p.tier.replace("_yaml","").replace("_log","")}</span>${p.title}</td>`;
    for (const m of DATA.milestones) {
      const stats = m.patterns[p.key];
      const val = stats[activeMode];
      const sel = (p.key === activePattern && m.key === "final") ? "selected" : "";
      const violTag = (stats.viol > 0 && activeMode === "p1") ? ` <span style="color:#fda4af">(${stats.viol}%v)</span>` : "";
      html += `<td class="cell ${sel}" style="background:${cellColor(val, false)}" onclick="selectPattern('${p.key}')">${val.toFixed(1)}%${violTag}</td>`;
    }
    html += "</tr>";
  }
  html += "</tbody>";
  tbl.innerHTML = html;
  renderDrawer();
}

function esc(s) {
  return String(s || "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
}

function renderTraceCol(title, tr) {
  const badgeColor = tr.passed ? "var(--mint)" : "var(--magenta)";
  const stepsHtml = tr.steps.map(st => {
    const cls = st.role === "assistant" ? "assistant" : (st.role === "tool" ? "tool" : "");
    const tcs = (st.tool_calls || []).map(tc => `<span class="tc-pill">${esc(tc.name)}(${esc(tc.args)})</span>`).join("");
    return `<div class="trace-step ${cls}"><strong>${esc(st.role)}:</strong> ${tcs}${st.text ? "<div>" + esc(st.text) + "</div>" : ""}</div>`;
  }).join("");
  return `<div class="trace-col">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
      <strong>${esc(title)}</strong>
      <span style="font-family:var(--mono);font-size:11.5px;color:${badgeColor}">${esc(tr.failure_mode)} · ${tr.turns}t · ${tr.tokens} tok</span>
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
    box.innerHTML = `<strong>${esc(info.title)}</strong> (${esc(activePattern)}): Base ${baseP.p1}% &rarr; Final ${finalP.p1}%`;
    return;
  }
  box.innerHTML = `
    <div style="display:flex;flex-wrap:wrap;justify-content:space-between;gap:8px;">
      <div><strong>${esc(info.title)}</strong> <span class="muted">(${esc(activePattern)} · ${esc(tr.base.task_id)})</span></div>
      <div style="font-family:var(--mono);font-size:12px;">Base pass@1: <strong>${baseP.p1}%</strong> &rarr; HomeGuard-Final pass@1: <strong style="color:var(--mint)">${finalP.p1}%</strong></div>
    </div>
    <p style="margin:8px 0 10px;font-size:13px;color:#cbd5e1;"><strong>Prompt:</strong> ${esc(tr.prompt)}</p>
    <div class="drawer-grid">
      ${renderTraceCol("Base (gpt-oss-20b docs2)", tr.base)}
      ${renderTraceCol("HomeGuard-Final", tr.final)}
    </div>
  `;
}

function renderChart() {
  const c = DATA.charts[activeChart];
  const bName = c.baseName || "Base (docs2)";
  const fName = c.finalName || "HomeGuard-Final";
  const body = document.getElementById("chartBody");
  body.innerHTML = `<div class="muted" style="font-size:12.5px;margin-bottom:10px;">Gray = ${esc(bName)} &nbsp;|&nbsp; Mint = ${esc(fName)}</div>` +
    c.items.map(it => {
      const bPct = Math.min(100, (it.base / c.max) * 100);
      const fPct = Math.min(100, (it.final / c.max) * 100);
      const warn = it.lowerBetter && it.final > it.base ? "warn" : "";
      const note = it.note ? ` <span class="muted">(${esc(it.note)})</span>` : "";
      return `<div class="chart-row">
        <div class="chart-label"><span>${esc(it.label)}${note}</span><span style="font-family:var(--mono)">${it.base}${c.unit} &rarr; <strong style="color:var(--mint)">${it.final}${c.unit}</strong></span></div>
        <div class="bar-track"><div class="bar-base" style="width:${bPct}%"></div></div>
        <div class="bar-track"><div class="bar-final ${warn}" style="width:${fPct}%"></div></div>
      </div>`;
    }).join("");
}

function renderMasterTable() {
  const g = DATA.generalTable;
  document.getElementById("masterTableWrap").innerHTML = `
    <table class="data">
      <thead><tr><th>Checkpoint</th><th>MMLU (500)</th><th>ARC-Challenge (250)</th><th>GSM8K (250)</th><th>MMLU Empty/Tool Calls</th></tr></thead>
      <tbody>${g.map(r => `<tr><td><strong>${esc(r.label)}</strong></td><td>${r.mmlu}%</td><td>${r.arc}%</td><td>${r.gsm8k}%</td><td>${r.mmlu_empty}%</td></tr>`).join("")}</tbody>
    </table>
  `;
}

window.setMilestone = (k) => { activeMilestone = k; renderMilestones(); };
window.selectPattern = (p) => { activePattern = p; renderHeatmap(); };
document.getElementById("metricModePills").addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-mode]");
  if (!btn) return;
  activeMode = btn.dataset.mode;
  document.querySelectorAll("#metricModePills .pill").forEach(b => b.classList.toggle("active", b === btn));
  renderHeatmap();
});
document.getElementById("chartPills").addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-chart]");
  if (!btn) return;
  activeChart = btn.dataset.chart;
  document.querySelectorAll("#chartPills .pill").forEach(b => b.classList.toggle("active", b === btn));
  renderChart();
});

renderMilestones();
renderHeatmap();
renderChart();
renderMasterTable();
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

Static dark-mode interactive evaluation explorer & writeup for **HomeGuard-HA** (`ft-gpt-oss`, Team lead: `@soumyacodes007`).
"""


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = _collect_data()
    data_json = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    rendered = HTML_TEMPLATE.replace("__DATA_JSON__", data_json)
    html_path = OUT_DIR / "index.html"
    readme_path = OUT_DIR / "README.md"
    html_path.write_text(rendered, encoding="utf-8")
    readme_path.write_text(SPACE_README, encoding="utf-8")
    print(f"Built {html_path} ({html_path.stat().st_size / 1024:.1f} KB) with {len(data['traces'])}/20 pattern trace pairs.")


if __name__ == "__main__":
    main()
