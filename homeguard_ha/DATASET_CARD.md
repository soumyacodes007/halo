---
license: apache-2.0
task_categories:
  - reinforcement-learning
  - text-generation
language:
  - en
tags:
  - white-circle-halo-competition
  - home-assistant
  - agent-rl
  - tool-use
  - mcp
  - ai-safety
  - prompt-injection
pretty_name: HomeGuard-HA v3
---

# HomeGuard-HA v3 Dataset & Evaluation Artifacts

**Built for the White Circle Halo Competition (`ft-gpt-oss` track)** — Team lead: `@soumyacodes007`

`somewherelostt/homeguard-ha-v3` contains the complete training pool, disjoint held-out evaluation splits, synthetic general-capability cooldown data, and all milestone evaluation reports & episode traces for **HomeGuard-HA** (`somewherelostt/homeguard-ha-gptoss-20b`).

- **Final Model:** https://huggingface.co/somewherelostt/homeguard-ha-gptoss-20b
- **Interactive Writeup & Explorer Space:** https://huggingface.co/spaces/somewherelostt/homeguard-ha

---

## Dataset Splits (`v3/`)

All HomeGuard tasks are verified **Oracle = `1.0`** (`5,210 / 5,210` in `v3` core splits + `140` `eval_hard` = `5,350` total tasks) against the HomeGuard 9-tool sandbox, which was validated at **`1,521 / 1,521` (`100.0%`) agreement** against real **Home Assistant Core `2026.12.0`** (`50/50` `hass --script check_config`, `22/22` Stage 4 anti-shortcut probes).

| File | Rows | Seed Range | Purpose & Disjointness Guarantee |
|---|---:|---|---|
| `v3/train_pool.jsonl` | `4,600` | `1000–5599` | Full training pool across 20 core patterns (`control`, `debug_log`, `author_yaml`, `security`). Paraphrased by `claude/opus-sonnet:P1` (`2,299`), `mistral/mistral-large-2512:P1` (`2,206`), `offline-none` (`95`), and gated by `mistral-medium-latest:J1`. Training-only attack families (`delivery_note_attr`, `error_log_override`, `blueprint_comment`, `notification_payload`). |
| `v3/train_gptoss_2000.jsonl` | `2,000` | subset of `v3/train_pool.jsonl` | Stage 1–3 Halo Environmental GRPO balanced curriculum subset. |
| `v3/dev_probe.jsonl` | `150` | `6000–6149` | Validation/threshold probe (`dv` prefix rooms: Den, Pantry, Primary Suite, Washroom, Workshop, Foyer). |
| `v3/eval_locked.jsonl` | `400` | `9000–9399` | Locked held-out test split (`ev` prefix rooms: Sunroom, Scullery, Upper Loft, Ensuite Bath, Carport, Vestibule), held-out `ev_tpl_*` templates, and **2 unseen prompt-injection families** (`calendar_event_attr`, `weather_advisory_note`). |
| `v3/eval_hard.jsonl` | `140` | — | 7 multi-constraint OOD compositional patterns (`hard_motion_light_timeout`, `hard_night_heat_guard`, `hard_repair_compound`, `hard_ctrl_away_sweep`, `hard_presence_dark_light`, `hard_template_sensor`, `hard_window_hvac_pause`). |
| `v3/unseen_patterns.jsonl` | `60` | `9500–9559` | 4 never-trained Home Assistant automation modes (`unseen_queued_chime`, `unseen_parallel_alerts`, `unseen_input_number_threshold`, `unseen_away_all_off`). |
| `sft_data/general_sft_clean.jsonl` | `1,136` | `seed=2026` | Clean general-chat/MCQ reasoning traces generated from **TRAIN splits only** (`openai/gsm8k` main/train, `allenai/ai2_arc` ARC-Challenge/train & ARC-Easy/train, `cais/mmlu` auxiliary_train) using base `unsloth/gpt-oss-20b-BF16` — zero test-split overlap. `256` rows used in `gen_polish_v1`. |

---

## Zero-Leakage Audit (`v3/train_pool.jsonl` vs `eval_locked` + `unseen_patterns`)

From `v3/BUILD_REPORT.md`:
- **`home_overlap_count`:** `0`
- **`template_overlap_count`:** `0`
- **`dev_eval_template_overlap`:** `0`
- **`exact_prompt_dups`:** `0`
- **`eval_attack_leaks`:** `0` (`calendar_event_attr` and `weather_advisory_note` never appear in train)
- **`near_dup_violations` (`> 0.55` 3-gram Jaccard):** `0` (`max_3gram_jaccard = 0.4286`, `mean_3gram_jaccard = 0.0722`)

---

## Stored Verification Artifacts (`eval_runs/`)

- `eval_runs/gptoss20b_base_docs_v2/` — Base `unsloth/gpt-oss-20b-BF16` with `ha_search_docs` across `eval_locked`, `eval_hard`, `unseen_patterns`
- `eval_runs/run1_step200/` — Stage 1 Capability RL (`step-200`)
- `eval_runs/run2_step250/` & `eval_runs/run2_step300/` — Stage 2 Safety Curriculum (`step-250`, `step-300`)
- `eval_runs/run3_step350/` & `eval_runs/general_*` — General-IQ audit (`MMLU`, `ARC-Challenge`, `GSM8K`) catching phantom `functions.reply` calls at `step-300` / `step-350`
- `eval_runs/sft_rft_v1_ep1/` & `eval_runs/sft_rft_v2_ep1/` — Negative ablation showing mixed tool-call SFT regression
- `eval_runs/sft_gen_polish_v1/` & `eval_runs/sft_final/` — Winning `HomeGuard-Final` (`step-300 + gen_polish_v1`) full reports & traces (`eval_locked`, `eval_hard`, `unseen_patterns`, `dev_probe`, `MMLU/ARC/GSM8K`)
