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
- **Repo / Branch Rules:** Work strictly on `origin work` (`soumyacodes007/halo-private`). Never touch `pyproject.toml` or `uv.lock`, and never push to `public` (`soumyacodes007/halo`) until the Final Ship Gate.

---

## Stage Progress Chart

| Stage / Workstream | Issue | Owner | Status | Key Evidence / Scope |
|---|---|---|---|---|
| **0. Workspace & Manifest** | [#1](https://github.com/soumyacodes007/halo-private/issues/1) | `@soumyacodes007` | **DONE** | `halo-private` cloned (`base_commit: f872dce7b4711790923f7981f4140d48be60b4d3`), manifest synced & pushed (`9af7349e`, `628eb673`) |
| **1. Core Validation & Sim Engine** | [#2](https://github.com/soumyacodes007/halo-private/issues/2) | `@soumyacodes007` | **DONE** | `models.py`, `ha_validator.py`, `ha_simulator.py`, `reward.py`, `tests/test_engine.py` (`628eb673`); `64 passed in 0.62s`, `0.1999 ms/episode` (`19.99 ms` for 100 episodes) |
| **2. MCP Server, Halo Env & Policies** | [#3](https://github.com/soumyacodes007/halo-private/issues/3) | `@soumyacodes007` | **NEXT** | 6-tool `ha_mcp_server.py`, `HomeGuardHAEnvironment`, `policies.json` (`max_retries: 8`, `view: full` tool-arg coverage) |
| **3. Docs Grounding, Seed Synth & 3-Model Probe** | [#4](https://github.com/soumyacodes007/halo-private/issues/4) | `@soumyacodes007` | PENDING | Firecrawl HA 2026 docs, `gen_ha_dataset.py`, Swarm `dev_probe`/`eval_locked`, `Mistral Large` solvability, 3-model OpenRouter probe, generate 4,600 raw tasks + `train_sample_100.jsonl` |
| **4. 4,600-Task Train Pool Hygiene & Human QA** | [#5](https://github.com/soumyacodes007/halo-private/issues/5) | `@Somewherelostt` | PENDING | `@Somewherelostt` runs fresh-context agent review so `@soumyacodes007` & `@Somewherelostt` validate feedback jointly + completes **100-row human verification check** before dedup/variance filter & private HF push |
| **5. Smoke Test & Muse-Glimmer-30B Gate** | [#6](https://github.com/soumyacodes007/halo-private/issues/6) | `@soumyacodes007` | PENDING | `Qwen3-4B` HF Jobs smoke + Modal `2× B200` `Muse-Glimmer-30B` Gate Test mounted at `/workspace` |
| **6. RL Training & 3-Way Ablation** | [#7](https://github.com/soumyacodes007/halo-private/issues/7) | `@soumyacodes007` | PENDING | Full RL + ablation (`full` vs `no-WC` vs `no-sim`) + mid-run 4-part General Check |
| **7. Final Eval, Real `hass` Check & Export** | [#8](https://github.com/soumyacodes007/halo-private/issues/8) | `@soumyacodes007` | PENDING | 3-seed + fresh `--seed` eval, final 4-part General Check, `hass --script check_config`, `home-assistant-datasets`, export `sample_traces.json` & `final_metrics.json`, make HF public |
| **Launch 1. Lovable Platform Demo** | [#9](https://github.com/soumyacodes007/halo-private/issues/9) | `@Somewherelostt` | **ACTIVE** | 24-hr interactive smart-home floorplan & timeline scrubber |
| **Launch 2. Frontend Landing Page** | [#10](https://github.com/soumyacodes007/halo-private/issues/10) | `@Somewherelostt` | **ACTIVE** | Public project landing page (architecture, safety checks, demo, metrics & HF links) |
| **Launch 3. Launch Video** | [#11](https://github.com/soumyacodes007/halo-private/issues/11) | `@Somewherelostt` | **ACTIVE** | End-to-end walkthrough (24h floorplan comparison, White Circle catch, `hass` verification, ablation results) |
| **Launch 4. Technical Writeup & `SUBMISSION.md`** | [#12](https://github.com/soumyacodes007/halo-private/issues/12) | `@Somewherelostt` | **ACTIVE** | Clean, no-slop technical writeup synced into `competition/SUBMISSION.md` (`Team lead: @Somewherelostt`) |
| **Launch 5. X Launch Post (`finetune.post`)** | [#13](https://github.com/soumyacodes007/halo-private/issues/13) | `@Somewherelostt` | **ACTIVE** | Launch thread with video, metrics chart, Lovable demo, landing page & public HF links |

---

## Engineering Checklist (`@soumyacodes007`)

### Stage 0 — Workspace & Manifest (DONE — [#1](https://github.com/soumyacodes007/halo-private/issues/1))
- [x] Clone & bootstrap `halo-private` via Halo `setup.sh` on branch `work` (`base_commit: f872dce7b4711790923f7981f4140d48be60b4d3`).
- [x] Install `halo-competition` GitHub App and record `AGENTS.md` §2 acknowledgment (`@soumyacodes007, 2026-12-04`).
- [x] Configure `competition/submission.yaml` (`track: "ft-meta"`, `model: "meta-models/Muse-Glimmer-30B"`, `partner_tracks: [white-circle, modal, firecrawl, openrouter, lovable]`) and `competition/SUBMISSION.md` (`Team lead: @Somewherelostt`), verified with exact key parity (`9af7349e`, `628eb673`).

### Stage 1 — Core Validation & 24-Hour Sim Engine (DONE — [#2](https://github.com/soumyacodes007/halo-private/issues/2))
- [x] Build `homeguard_ha/models.py`, `homeguard_ha/ha_validator.py`, `homeguard_ha/ha_simulator.py`, and `homeguard_ha/reward.py` using stdlib + `PyYAML` + `pydantic` + `jinja2` (zero `pyproject.toml`/`uv.lock` changes).
- [x] Enforce HA 2026.7 schema rules (`triggers`/`conditions`/`actions`, `trigger:`/`action:`, `options.behavior`, variable ordering, Jinja safety, entity existence).
- [x] Implement 24-hour discrete-event simulator (`for:` cancellation, `numeric_state` crossings, `wait_for_trigger` + `timeout`, `single`/`restart`/`queued`/`parallel` modes, midnight wraparound, weekday rollover, sibling preservation).
- [x] Verify unit tests and latency benchmark: `python -m pytest homeguard_ha/tests/test_engine.py -v` -> `64 passed in 0.62s`; 100 multi-event episodes averaged `0.1999 ms/episode` (`19.99 ms` total), pushed in `628eb673`.

### Stage 2 — 6-Tool MCP Server, Halo Environment & White Circle Policies (NEXT — [#3](https://github.com/soumyacodes007/halo-private/issues/3))
- [ ] Implement 6-tool `homeguard_ha/ha_mcp_server.py` (state inspection, entity/service lookup, YAML validate, 24h dry-run sim, apply/update automation, delete/rollback) wired to `ha_validator.py` & `ha_simulator.py`.
- [ ] Implement `HomeGuardHAEnvironment` Halo environment wrapper + multi-turn episode loop + trajectory/metric logging.
- [ ] Author White Circle `policies.json` via `halo run create-whitecircle-policies` covering **both** assistant messages AND tool arguments (`view: full`), with `max_retries: 8` and low `rollout_actor_budget` on promo projects.
- [ ] Add integration tests verifying multi-turn MCP tool execution, policy interception/retry behavior, and reward shaping; push to `origin work`.

### Stage 3 — Docs Grounding, Seed Synthesis & 3-Model Baseline Probe ([#4](https://github.com/soumyacodes007/halo-private/issues/4))
- [ ] Crawl & index Home Assistant 2026 schema/automation docs via Firecrawl into clean local reference fixtures.
- [ ] Build `gen_ha_dataset.py` and synthesize balanced task families (adversarial safety refusals, subtle YAML/Jinja bugs, multi-room state transitions, automation repair without clobbering siblings).
- [ ] Generate Swarm `dev_probe` and locked `eval_locked` splits (zero task/home overlap with training data).
- [ ] Verify task solvability with `Mistral Large` and run 3-model baseline probe (`Muse-Glimmer-30B` base + two reference models via OpenRouter) on `dev_probe`.
- [ ] Generate raw ~4,600-task training pool & export `train_sample_100.jsonl` for `@Somewherelostt`'s Stage 4 hygiene & human verification pass; after joint sign-off, apply fixes, run dedup + rollout-variance filtering (drop 100% pass / 0% pass tasks), and push cleaned dataset to **private** Hugging Face repo.

### Stage 5 — Smoke Test & `Muse-Glimmer-30B` Gate Test ([#6](https://github.com/soumyacodes007/halo-private/issues/6))
- [ ] Run `Qwen3-4B` end-to-end smoke test on HF Jobs to verify Halo trainer, MCP server, and White Circle loop before heavy GPU spend.
- [ ] Run **Muse-Glimmer-30B Gate Test** on Modal `2× B200` from the `halo-private` checkout **mounted at `/workspace`** (not baked into `1.3.0` image):
  - Verify vLLM flags: `--tool-call-parser muse_glimmer --reasoning-parser muse_glimmer`
  - Verify template: `--chat-template jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja` (`force_chat_template: true`)
  - Confirm multi-turn environmental GRPO step stability, gradients, and White Circle tool-arg blocking.

### Stage 6 — Full RL Run & 3-Way Ablation ([#7](https://github.com/soumyacodes007/halo-private/issues/7))
- [ ] Run full `Muse-Glimmer-30B` environmental GRPO training on Modal `2× B200` with checkpointing.
- [ ] Complete mid-run **4-part General Check** (reasoning quality, tool-call validity, safety adherence, non-degradation vs base).
- [ ] Run 3-way ablation on matched compute/steps:
  1. **Full HomeGuard-HA** (24h Simulator reward + White Circle `view: full`)
  2. **No-White-Circle** (Simulator reward only)
  3. **No-Simulator** (Syntax/Schema validator only)

### Stage 7 — Final Eval, Real `hass` Check & Artifact Export ([#8](https://github.com/soumyacodes007/halo-private/issues/8))
- [ ] Run 3-seed evaluation on `eval_locked` + fresh out-of-distribution `--seed` eval script per Halo Dec 4 rules.
- [ ] Complete final **4-part General Check** on the winning checkpoint.
- [ ] Verify generated automations against real **`hass --script check_config`** (in Home Assistant Core container/env) AND benchmark against **`home-assistant-datasets`** (`door_left_open`, `humidity_fan`, `light_on_door`, `vacuum_pause`).
- [ ] Export `sample_traces.json` and `final_metrics.json` for `@Somewherelostt` (Lovable platform, landing page, launch video & writeup).
- [ ] Switch HF dataset & trained model repos from **private** to **public** (and verify license/attribution).

---

## Data Hygiene, Demo & Launch Checklist (`@Somewherelostt` — Team Lead)

- [x] **GitHub Collaborator Access:** `somewherelostt` confirmed as collaborator on `soumyacodes007/halo-private`.

### Stage 4 — 4,600-Task Train Pool Hygiene & Human Verification ([#5](https://github.com/soumyacodes007/halo-private/issues/5))
- [ ] **Fresh-Context Agent Review:** Run an independent fresh-context agent review on `@soumyacodes007`'s generated ~4,600-task pool and `train_sample_100.jsonl` to surface ambiguous prompts, unfair reward/simulator checks, data leaks, or broken HA entities.
- [ ] **Joint Feedback Validation:** Walk through the agent feedback together with `@soumyacodes007` and lock required dataset fixes.
- [ ] **100-Row Human Verification Check:** Manually verify all 100 rows in `train_sample_100.jsonl` and sign off in [Issue #5](https://github.com/soumyacodes007/halo-private/issues/5) before dedup, rollout-variance filtering, and private HF upload.

### Parallel Product Demo, Frontend & Launch (5 Deliverables)
- [ ] **1. Lovable Platform Demo ([#9](https://github.com/soumyacodes007/halo-private/issues/9)):** Build the 24-hour smart-home floorplan & event timeline scrubber on Lovable (`sample_traces.json` + `final_metrics.json`), comparing Base `Muse-Glimmer-30B` vs Trained `HomeGuard-HA` (24h side-effects, blocked unsafe tool calls, `hass --script check_config` pass rate).
- [ ] **2. Frontend Landing Page ([#10](https://github.com/soumyacodes007/halo-private/issues/10)):** Ship the public landing page for HomeGuard-HA showcasing the problem, architecture, live/interactive demo embed, safety checks, Stage 7 results, and HF links.
- [ ] **3. Launch Video ([#11](https://github.com/soumyacodes007/halo-private/issues/11)):** Record a crisp end-to-end launch video (problem -> 24h floorplan comparison -> White Circle tool-arg safety catch -> real `hass --script check_config` verification -> ablation numbers).
- [ ] **4. Technical Writeup & `competition/SUBMISSION.md` ([#12](https://github.com/soumyacodes007/halo-private/issues/12)):**
  - Keep concise, technical, zero slop; verify **`Team lead: @Somewherelostt`** and **"Platforms used"** match `submission.yaml` partners (`White Circle`, `Modal`, `Firecrawl`, `OpenRouter`, `Lovable`, `Hugging Face`).
  - Cover exact sections: **Method** (6-tool MCP + `<1 ms` 24h sim + White Circle tool-arg guardrails), **Results** (3-seed `eval_locked`, fresh `--seed`, 3-way ablation, real `hass --script check_config`, `home-assistant-datasets`), **How to Reproduce**, and **Third-Party Materials** (HA Core, `hass-mcp` best practices, `home-assistant-datasets` licenses).
- [ ] **5. X Launch Post (`finetune.post`) ([#13](https://github.com/soumyacodes007/halo-private/issues/13)):** Draft and publish the launch thread with the launch video, clean metric chart, Lovable interactive demo link, landing page link, and public HF model/dataset links once Stage 7 goes public.

---

## Compute & API Budget Ledger

| Provider | Allocation / Cap | Planned Usage | Status / Spend |
|---|---|---|---|
| **Modal (`modal`)** | ~\$200 credits | `2× B200` `Muse-Glimmer-30B` Gate Test, Full RL, 3-way ablation, final eval | Ready (`\$0` spent) |
| **Hugging Face Jobs (`HF`)** | 150 HF Jobs credits | `Qwen3-4B` Stage 5 smoke test, dataset hosting | Ready (`0` spent) |
| **Mistral** | Existing quota/credits | Stage 3 synthetic task verification / solvability checks | Ready |
| **OpenRouter (`openrouter`)** | Existing quota/credits | Stage 3 3-model baseline probe | Ready |
| **White Circle (`white-circle`)** | Promo project (keep `rollout_actor_budget` low) | Stage 2 `view: full` tool-arg + assistant policies (`max_retries: 8`) | Ready |
| **Firecrawl (`firecrawl`)** | Existing quota/credits | Stage 3 Home Assistant 2026.7 documentation crawl | Ready |
| **Lovable (`lovable`)** | Existing workspace | Interactive 24h floorplan + timeline demo | Ready |

---

## Final Ship Gate (Before Dec 10, 2026, 11:59 PM CET / 10:59 PM UTC)

- [ ] Confirm diff vs `f872dce7b4711790923f7981f4140d48be60b4d3` has zero secrets, diff < 100 MB, every file < 10 MB, and `pyproject.toml` / `uv.lock` untouched.
- [ ] Verify `competition/submission.yaml` schema & key parity (`extra` values all strings, `track: "ft-meta"`, `final_review: true`), and sync `competition/SUBMISSION.md`.
- [ ] Push winning branch to `public work` (`git push public work`) **at least 6 hours before cutoff** (`<= Dec 10, 5:59 PM CET`).
- [ ] **Freeze:** Zero pushes to `public` after cutoff; submit Halo form with Lovable demo URL, public HF links, launch video, and X post link.
