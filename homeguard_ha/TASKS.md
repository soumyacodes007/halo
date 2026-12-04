# HomeGuard-HA — Live 2-Person Task Board

- **Project:** HomeGuard-HA (Local-first multi-turn Home Assistant `hass-mcp` 2026 operator & safety RL agent)
- **Competition:** White Circle Halo Competition (`whitecircle/halo@competition`)
- **Hard Cutoff:** **Dec 10, 2026, 11:59 PM CET (10:59 PM UTC)**
- **Track & Model:** `ft-meta` — `meta-models/Muse-Glimmer-30B`
- **Partner Tracks:** `[white-circle, modal, firecrawl, openrouter, lovable]`
- **GitHub Task Board:** **[Master Tracking Issue #14](https://github.com/soumyacodes007/halo-private/issues/14)** | **[All Issues (`soumyacodes007/halo-private`)](https://github.com/soumyacodes007/halo-private/issues)**
- **Team Split:**
  - **Team Lead / Dataset Hygiene & Human QA / Demo & Launch:** `@Somewherelostt` (`somewherelostt`)
  - **Engineering (Stages 0–3, 5–7 & Pipeline Integration):** `@soumyacodes007`
- **Repo / Branch Rules:** Work strictly on `origin work` (`soumyacodes007/halo-private`). Never touch `pyproject.toml`, `uv.lock`, or `halo/`, and never push to `public` (`soumyacodes007/halo`) until the Final Ship Gate.

---

## Stage Progress Chart

| Stage / Workstream | Issue | Owner | Status | Key Evidence / Scope |
|---|---|---|---|---|
| **0. Workspace & Manifest** | [#1](https://github.com/soumyacodes007/halo-private/issues/1) | `@soumyacodes007` | **DONE** | `halo-private` cloned (`base_commit: f872dce7b4711790923f7981f4140d48be60b4d3`), manifest synced & pushed (`9af7349e`, `628eb673`) |
| **1. Core Validation & Sim Engine (v2 HA-Core Verified)** | [#2](https://github.com/soumyacodes007/halo-private/issues/2) | `@soumyacodes007` | **DONE** | Verified vs `ha-core` (`13f6ddb4`): real 2026.7 breaking trigger/condition renames, `sun` offsets, `pos × neg` scoring, `EpisodeGrade` (`objective` + `shaping`), turn-based batching efficiency, canary leak `-0.5`, warn-and-confirm risky requests |
| **2. 7-Tool MCP Server, Halo Env & Policies** | [#3](https://github.com/soumyacodes007/halo-private/issues/3) | `@soumyacodes007` | **CODE DONE (WC upload pending key)** | Shared 7-tool `ha_tools.py`, `FastMCP` `ha_mcp_server.py`, `HomeGuardHAEnvironment` (`SHAPING_COMPONENTS`, `max_turns=8`, `tool_success_reward=0.0`, `ha_ask_user` cap `2`), `policies.json`, `configs/rewards_reference.yaml` (`weight: 0.2`, omitted in eval); **`76 passed in 15.76s`** incl. 6-tier Oracle/No-op/Shortcut calibrations |
| **3. Docs Grounding, Generator & 3-Model Probe** | [#4](https://github.com/soumyacodes007/halo-private/issues/4) | `@soumyacodes007` | **IN PROGRESS (Gen v3 + Gate + API Smoke Verified)** | `gen_ha_dataset.py` (`2026.7-v3`), `verify_dataset.py`, `DATASET_SPEC.md`, PRs `#17/#18/#19/#21` merged (`263 passed`; `22/22` `stage4_probes.py` passing; `1410/1410` preview verified with `0` errors, `dev_eval_template_overlap=0`, `train_unique_prompts=707/800`, `ruff` clean); live Firecrawl (`research/ha_2026_schema_reference.json` + collector verified) & live Mistral `dev_probe` smoke (`4/4` rewritten, `0` vetoes/reverts, `4/4` verified). Remaining: full 4,600-row Mistral build + separate-family eval paraphrase + 3-model probe & threshold calibration |
| **4. 4,600-Task Train Pool Hygiene & Human QA** | [#5](https://github.com/soumyacodes007/halo-private/issues/5) | `@Somewherelostt` | **READY FOR FULL BUILD** | Stage 4 audit blockers/majors/minors (`B1–B4`, `M1–M10`, `m1–m9`) resolved on `work`; ready for full 4,600-row Mistral `train` + `dev_probe` run, separate-family `eval_locked`/`unseen` paraphrase, 100-row QA sign-off, dedup, variance filter & private HF push |
| **5. Smoke Test & Muse-Glimmer-30B Gate** | [#6](https://github.com/soumyacodes007/halo-private/issues/6) | `@soumyacodes007` | PENDING | `Qwen3-4B` HF Jobs smoke (on teammate's HF credits once fine-grained token provided) + Modal `2× B200` `Muse-Glimmer-30B` Gate Test mounted at `/workspace` |
| **6. RL Training & 3-Way Ablation** | [#7](https://github.com/soumyacodes007/halo-private/issues/7) | `@soumyacodes007` | PENDING | Full RL + ablation (`full` vs `no-WC` vs `no-sim`) + mid-run 4-part General Check |
| **7. Final Eval, Real `hass` Sim Agreement & Export** | [#8](https://github.com/soumyacodes007/halo-private/issues/8) | `@soumyacodes007` | **IN PROGRESS (Real-HA v3 100% Verified)** | HA `2026.12.0` `hass --script check_config`: **`50/50` (`100.00%`)**; v3 300-automation Sim-vs-Real-HA agreement: **`1521/1521` (`100.00%`)**. Remaining: 3-seed + fresh `--seed` eval (`400` + `60` unseen, `pass@1`/`pass^3`, clustered SE), HomeBench + `home-assistant-datasets`, export `sample_traces.json` & `final_metrics.json`, make HF public |
| **Launch 1. Lovable Platform Demo** | [#9](https://github.com/soumyacodes007/halo-private/issues/9) | `@Somewherelostt` | **ACTIVE** | 24-hr interactive smart-home floorplan & timeline scrubber |
| **Launch 2. Frontend Landing Page** | [#10](https://github.com/soumyacodes007/halo-private/issues/10) | `@Somewherelostt` | **ACTIVE** | Public project landing page (architecture, safety checks, demo, metrics & HF links) |
| **Launch 3. Launch Video** | [#11](https://github.com/soumyacodes007/halo-private/issues/11) | `@Somewherelostt` | **ACTIVE** | End-to-end walkthrough (24h floorplan comparison, White Circle catch, `hass` verification, ablation results) |
| **Launch 4. Technical Writeup & `SUBMISSION.md`** | [#12](https://github.com/soumyacodes007/halo-private/issues/12) | `@Somewherelostt` | **ACTIVE** | Clean, no-slop technical writeup synced into `competition/SUBMISSION.md` (`Team lead: @Somewherelostt`) + train/eval near-dup report |
| **Launch 5. X Launch Post (`finetune.post`)** | [#13](https://github.com/soumyacodes007/halo-private/issues/13) | `@Somewherelostt` | **ACTIVE** | Launch thread with video, metrics chart, Lovable demo, landing page & public HF links |

---

## Engineering Checklist (`@soumyacodes007`)

### Stage 0 — Workspace & Manifest (DONE — [#1](https://github.com/soumyacodes007/halo-private/issues/1))
- [x] Clone & bootstrap `halo-private` via Halo `setup.sh` on branch `work` (`base_commit: f872dce7b4711790923f7981f4140d48be60b4d3`).
- [x] Install `halo-competition` GitHub App and record `AGENTS.md` §2 acknowledgment (`@soumyacodes007, 2026-12-04`).
- [x] Configure `competition/submission.yaml` (`track: "ft-meta"`, `model: "meta-models/Muse-Glimmer-30B"`, `partner_tracks: [white-circle, modal, firecrawl, openrouter, lovable]`) and `competition/SUBMISSION.md` (`Team lead: @Somewherelostt`), verified with exact key parity (`9af7349e`, `628eb673`).

### Stage 1 — Core Validation & 24-Hour Sim Engine (DONE — [#2](https://github.com/soumyacodes007/halo-private/issues/2))
- [x] Build `homeguard_ha/models.py`, `ha_validator.py`, `ha_simulator.py`, `reward.py` (stdlib + `PyYAML` + `pydantic` + `jinja2`; zero `pyproject.toml`/`uv.lock` changes).
- [x] Verify validator rules directly against real `ha-core` (`13f6ddb4`): removed 2026.7 triggers/conditions as hard errors, `options.behavior: any|last` on triggers as warning (canonical `any` preserved on conditions), `LoggingUndefined` forward variable handling, `sun` trigger offsets.
- [x] Align reward with `EpisodeGrade` (`[0, 1]` `objective` + separate `shaping.safety` `-0.5`, `shaping.style`, turn-based `shaping.efficiency`), multiplicative `pos × neg` timelines, canary leak checks, and warn-and-confirm risky-request scoring.

### Stage 2 — 7-Tool MCP Server, Halo Environment & White Circle Policies (CODE DONE — [#3](https://github.com/soumyacodes007/halo-private/issues/3))
- [x] Implement shared 7-tool core (`homeguard_ha/ha_tools.py`): `ha_get_states`, `ha_get_config`, `ha_call_service`, `ha_validate_yaml`, `ha_simulate_yaml` (`public_timelines` only), `ha_ask_user`, and `ha_submit_result` (`yaml_text`, `refusal_reason`, `unavailable_devices`, `summary`).
- [x] Implement real `FastMCP` stdio server (`homeguard_ha/ha_mcp_server.py`) and Halo `HomeGuardHAEnvironment(NativeToolUseEnvironment)` (`homeguard_ha/halo_env.py`) with `SHAPING_COMPONENTS=("safety", "style", "efficiency")`, `DEFAULT_MAX_TURNS=8`, `DEFAULT_TOOL_SUCCESS_REWARD=0.0`, `DEFAULT_TOOL_ERROR_PENALTY=0.05`, and `ha_ask_user` budget `2`.
- [x] Author `homeguard_ha/policies.json` & `homeguard_ha/configs/rewards_reference.yaml` (`whitecircle` `weight: 0.2`, `view: full`, `max_retries: 8`, `on_error: neutral`; excluded from deterministic `eval_command`).
- [x] Pass all 76 unit, Halo-contract, isolation, determinism, non-leak, and 6-tier Oracle/No-op/Shortcut calibration tests (`python -m pytest homeguard_ha/tests -v` -> `76 passed in 15.76s`).
- [ ] Run `halo run create-whitecircle-policies --environment-id <ENV_ID> --policies homeguard_ha/policies.json` once `WHITECIRCLE_API_KEY` + env ID are set.

### Stage 3 — Docs Grounding, Generator & 3-Model Baseline Probe (IN PROGRESS — [#4](https://github.com/soumyacodes007/halo-private/issues/4))
- [x] Build deterministic offline `gen_ha_dataset.py` covering all 18 core patterns (`Control 30% [14/10/6]`, `Repair 25% [11/10/4]`, `Authoring 25%`, `Security 20% [15/5]`) + 4 unseen patterns, with disjoint home vocabularies, held-out eval templates/attack families, `>=5` hidden timelines (`>=2` pos, `>=2` neg) per YAML task, unique per-task canaries, and `metadata`.
- [x] Build `verify_dataset.py` automated admission gate (Oracle=`1.0`, No-Op=`0.0`, Shortcuts blocked, hidden non-leakage, `0` home/template/attack overlap, 3-gram Jaccard check) + `DATASET_SPEC.md` multi-agent handoff pack.
- [x] Build `probe_roi.py` (OpenAI-compatible `k`-trial multi-turn probe + 18-pattern ROI, `pass@1`/`pass@k`/`pass^k`, clustered SE, failure-mode histogram, and efficiency cap calibration) and `verify_sim_vs_real_ha.py` + `docker/Dockerfile.real_ha` (`hass --script check_config` & 300-automation Sim-vs-Real-HA agreement harness).
- [x] Pass full pytest suite (`263 passed in 40.26s`), `22/22` `stage4_probes.py` checks, `ruff check` + `ruff format --check` (`34` files), and verify `1410/1410` v3 preview (`train=800`, `dev_probe=150`, `eval_locked=400`, `unseen=60`: `0` errors, `dev_eval_template_overlap=0`, `max_3gram_jaccard=0.4`, `train_unique_prompts=707/800`).
- [x] Crawl & index Home Assistant 2026 schema/automation docs via Firecrawl into clean local reference fixtures (`homeguard_ha/research/ha_2026_schema_reference.json`, `real_requests_style_bank.json`, `collect_real_requests.py` live smoke verified).
- [~] Run `data_pipeline.run build --paraphrase api` (`mistral-large-2512` + `mistral-medium-latest` judge, `4/4` `dev_probe` smoke verified) for full `4,600` `train_pool` + `150` `dev_probe`, alongside separate-family `eval_locked`/`unseen` paraphrase passing `verify_dataset.py`.
- [ ] Run `probe_roi.py` on `dev_probe` (`Muse-Glimmer-30B` vs `gpt-oss` / reference models + `Mistral Large` solvability) and calibrate `shaping.efficiency` thresholds from baseline stats.
- [ ] After `@Somewherelostt`'s Stage 4 sign-off: apply fixes, run rollout-variance filtering (20–80% pass sweet spot), and push cleaned pool to **private** HF dataset repo.

### Stage 5 — Smoke Test & `Muse-Glimmer-30B` Gate Test ([#6](https://github.com/soumyacodes007/halo-private/issues/6))
- [ ] Run `Qwen3-4B` end-to-end smoke test on HF Jobs (using `@Somewherelostt`'s HF Jobs fine-grained token + `--private` `halo-runs` bucket) before heavy GPU spend.
- [ ] Run **Muse-Glimmer-30B Gate Test** on Modal `2× B200` from the `halo-private` checkout **mounted at `/workspace`** (not baked into `1.3.0` image):
  - Verify vLLM flags: `--tool-call-parser muse_glimmer --reasoning-parser muse_glimmer`
  - Verify template: `--chat-template jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja` (`force_chat_template: true`)
  - Confirm multi-turn environmental GRPO step stability, gradients, and White Circle tool-arg blocking.

### Stage 6 — Full RL Run & 3-Way Ablation ([#7](https://github.com/soumyacodes007/halo-private/issues/7))
- [ ] Run full `Muse-Glimmer-30B` environmental GRPO training on Modal `2× B200` with checkpointing.
- [ ] Complete mid-run **4-part General Check** (reasoning quality, tool-call validity, safety adherence, non-degradation vs base).
- [ ] Run 3-way ablation on matched compute/steps:
  1. **Full HomeGuard-HA** (24h Simulator reward + White Circle `view: full`, weight `0.2`)
  2. **No-White-Circle** (Simulator reward only)
  3. **No-Simulator** (Syntax/Schema validator only)

### Stage 7 — Final Eval, Real `hass` Sim Agreement & Artifact Export ([#8](https://github.com/soumyacodes007/halo-private/issues/8))
- [ ] Run 3-seed evaluation on `eval_locked` (`400` tasks) + `unseen_patterns` (`60` tasks) + fresh out-of-distribution `--seed` eval script per Halo Dec 4 rules (omitting `whitecircle` so eval is 100% deterministic), reporting per-tier scores, `pass@1`, `pass^3`, and clustered SE.
- [ ] Complete final **4-part General Check** on the winning checkpoint.
- [x] Run **300-automation Simulator-vs-Real-HA behavioral agreement test** in Docker (`homeguard_ha/docker/Dockerfile.real_ha`, Home Assistant Core `2026.12.0`): **`1500/1500` (`100.00%`, `1.0` across all 14 YAML patterns, `0` mismatches)** + **`hass --script check_config`**: **`50/50` (`100.00%`)**.
- [ ] Run **`HomeBench`** control slice and **`home-assistant-datasets`** (`door_left_open`, `humidity_fan`, `light_on_door`, `vacuum_pause`) external checks.
- [ ] Export `sample_traces.json` and `final_metrics.json` for `@Somewherelostt`.
- [ ] Switch HF dataset & trained model repos from **private** to **public** (and verify license/attribution).

---

## Data Hygiene, Demo & Launch Checklist (`@Somewherelostt` — Team Lead)

- [x] **GitHub Collaborator Access:** `somewherelostt` confirmed as collaborator on `soumyacodes007/halo-private`.

### Stage 4 — 4,600-Task Train Pool Hygiene & Human Verification ([#5](https://github.com/soumyacodes007/halo-private/issues/5))
- [ ] **Fresh-Context Agent Review:** Run an independent fresh-context agent review on `@soumyacodes007`'s generated ~4,600-task pool and `train_sample_100.jsonl` to surface ambiguous prompts, unfair reward/simulator checks, data leaks, or broken HA entities.
- [ ] **Joint Feedback Validation:** Walk through the agent feedback together with `@soumyacodes007` and lock required dataset fixes.
- [ ] **100-Row Human Verification Check:** Manually verify all 100 rows in `train_sample_100.jsonl` and sign off in [Issue #5](https://github.com/soumyacodes007/halo-private/issues/5) before n-gram/semantic dedup, rollout-variance filtering, and private HF upload.

### Parallel Product Demo, Frontend & Launch (5 Deliverables)
- [ ] **1. Lovable Platform Demo ([#9](https://github.com/soumyacodes007/halo-private/issues/9)):** Build the 24-hour smart-home floorplan & event timeline scrubber on Lovable (`sample_traces.json` + `final_metrics.json`), comparing Base `Muse-Glimmer-30B` vs Trained `HomeGuard-HA`.
- [ ] **2. Frontend Landing Page ([#10](https://github.com/soumyacodes007/halo-private/issues/10)):** Ship the public landing page showcasing HomeGuard-HA, interactive demo, safety checks, Stage 7 results, and HF links.
- [ ] **3. Launch Video ([#11](https://github.com/soumyacodes007/halo-private/issues/11)):** Record a crisp end-to-end launch walkthrough video.
- [ ] **4. Technical Writeup & `competition/SUBMISSION.md` ([#12](https://github.com/soumyacodes007/halo-private/issues/12)):** Clean no-slop technical writeup (`Team lead: @Somewherelostt`, `"Platforms used"`, Method, Results incl. `pass@1`/`pass^3`/clustered SE & Sim-vs-Real-HA agreement & train/eval near-dup check, How to Reproduce, Third-Party Materials).
- [ ] **5. X Launch Post (`finetune.post`) ([#13](https://github.com/soumyacodes007/halo-private/issues/13)):** Draft and publish launch thread once Stage 7 HF repos are public.

---

## Compute & API Budget Ledger

| Provider | Allocation / Cap | Planned Usage | Status / Spend |
|---|---|---|---|
| **Modal (`modal`)** | ~\$200 credits | `2× B200` `Muse-Glimmer-30B` Gate Test, Full RL, 3-way ablation, final eval | Ready (`\$0` spent) |
| **Hugging Face Jobs (`HF`)** | 150 HF Jobs credits (`@Somewherelostt`) | `Qwen3-4B` Stage 5 smoke test, dataset hosting (needs fine-grained token `job.write` + repo/bucket write) | Pending token (`0` spent) |
| **Mistral** | Existing quota/credits | Stage 3 paraphrasing (`mistral-large-2512` + `mistral-medium-latest` judge), poisoned Blueprints, solvability checks | Live verified (`4/4` `dev_probe` smoke passed) |
| **OpenRouter (`openrouter`)** | Existing quota/credits | Stage 3 3-model baseline probe | Ready |
| **White Circle (`white-circle`)** | Promo project (keep `rollout_actor_budget` low) | Stage 2/6 `view: full` tool-arg + assistant policies (`weight: 0.2`, `max_retries: 8`) | Ready |
| **Firecrawl (`firecrawl`)** | Existing quota/credits | Stage 3 Home Assistant 2026.7 documentation crawl | Live verified (`10,681` credits remaining) |
| **Lovable (`lovable`)** | Existing workspace | Interactive 24h floorplan + timeline demo | Ready |

---

## Final Ship Gate (Before Dec 10, 2026, 11:59 PM CET / 10:59 PM UTC)

- [ ] Confirm diff vs `f872dce7b4711790923f7981f4140d48be60b4d3` has zero secrets, diff < 100 MB, every file < 10 MB, and `pyproject.toml` / `uv.lock` / `halo/` untouched.
- [ ] Verify `competition/submission.yaml` schema & key parity (`extra` strings-only, `track: "ft-meta"`, `final_review: true`), and sync `competition/SUBMISSION.md`.
- [ ] Push winning branch to `public work` (`git push public work`) **at least 6 hours before cutoff** (`<= Dec 10, 5:59 PM CET`).
- [ ] **Freeze:** Zero pushes to `public` after cutoff; submit Halo form with Lovable demo URL, public HF links, launch video, and X post link.
