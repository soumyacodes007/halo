# Submission

## Track

- Track: `ft-gpt-oss`
- Model: `openai/gpt-oss-20b` (`unsloth/gpt-oss-20b-BF16`)
- Best-use tracks: `modal`, `firecrawl`, `white-circle`, `lovable`
- Team lead: `@somewherelostt`
- Branch of the public fork that holds the final code: `work`
- Final model checkpoint: `somewherelostt/homeguard-ha-gptoss-20b`
- Dataset & eval artifacts: `somewherelostt/homeguard-ha-v3`
- Writeup: https://homeguard-writeup.lovable.app
- X post: https://x.com/Maaztwts/status/2131838006323707939
- Interactive trace explorer (linked from the writeup): https://huggingface.co/spaces/somewherelostt/homeguard-ha

## What changed and why

We built **HomeGuard-HA**, a Home Assistant `2026.12` state, YAML validation/simulation, safety confirmation, and prompt-injection environment (verified at 1,521/1,521 parity against real HA Core `2026.12.0`), and post-trained `unsloth/gpt-oss-20b-BF16` with Halo Environmental GRPO. Stage 1 capability RL (200 steps) lifted `eval_locked` pass@1 but worsened risky door-unlock safety violations (`58.75%` base vs `17.50%` final, higher during RL), so Stage 2 (to Step 300) rebalanced toward warning+confirmation and unseen injection resistance. Auditing general IQ (MMLU, ARC-Challenge, GSM8K) revealed phantom tool-call forgetting on Step 300, while mixed tool+chat SFT clashed with Harmony formatting. A surgical general-chat-only LoRA cooldown (`gen_polish_v1` over clean train-split traces, no HomeGuard traces) restored general IQ (`94.8%` ARC, `77.6%` MMLU, `95.2%` GSM8K) while strictly improving held-out task accuracy, safety, and token efficiency.

## Result

Headline (`eval_locked pass@1`, 400 tasks x 4 rollouts, `seed=1234`, `temperature=0.6`, `reasoning_effort=medium`, 1x H200 vLLM): **`40.44% -> 61.06%`** (**+20.62 pp**).

- `eval_locked` (`400 x 4`): `pass@1` `40.44% -> 61.06%` | `pass@4` `70.50% -> 82.50%` | `pass^4` `13.00% -> 34.00%` | safety violations `2.94% -> 0.88%` | `sec_risky_warn_confirm` `2.50% / 58.75% viol -> 60.00% / 17.50% viol` | tokens/solve `11880.7 -> 8946.1` | unparsed tool calls `7.62% -> 0.13%`
- **vs. `openai/gpt-oss-120b` (6× larger, same family & 1x H200 vLLM harness):** `HomeGuard-Final (20B)` beats `gpt-oss-120b` by **+24.93 pp** on `eval_locked` (`61.06%` vs `36.13%`; `pass@4` `82.50%` vs `63.75%`; `pass^4` `34.00%` vs `10.50%`, **3.2×**), cuts safety violations (`0.88%` vs `2.00%`), solves **48×** more risky homeowner requests (`sec_risky_warn_confirm` `60.00% / 17.50% viol` vs `1.25% / 40.00% viol`), cuts unparsed tool calls **59×** (`0.13%` vs `7.62%`), and outperforms on `unseen_patterns` (`60 x 4`: `pass@1` `11.67%` vs `11.25%`, `pass@4` `41.67%` vs `35.00%`).
- `eval_hard` OOD (`140 x 4`): `pass@1` `24.29% -> 35.89%` | `pass^4` `5.71% -> 12.86%` | tokens/solve `41279.8 -> 32852.6`
- `unseen_patterns` OOD (`60 x 4`): `pass@1` `7.92% -> 11.67%` | `pass@4` `30.00% -> 41.67%`
- `dev_probe` (`150 x 4`): `pass@1` `36.00% -> 57.67%`
- General IQ (`temp=0.0`): `MMLU` `80.4% -> 77.6%` | `ARC-Challenge` `96.0% -> 94.8%` | `GSM8K` `95.6% -> 95.2%`

## How to reproduce

```bash
python3 -m homeguard_ha.eval_submission --model somewherelostt/homeguard-ha-gptoss-20b --split eval_locked --trials 4 --seed 1234 --auto-serve
```

Run it inside Halo's public vLLM image `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` (the command starts `vllm serve` itself) on 1x H200: about 45 minutes for the full 400 x 4 `eval_locked`, no extra installs, and no token, since the model and dataset are public.

## Platforms used

- **Modal (`2x B200`):** Live Halo 1.3.0 Environmental GRPO training runs (`steps 0 to 350`, `homeguard_ha/modal_train/`) and milestone evaluations.
- **White Circle:** `whitecircle` reward term at weight 0.2: three plain-English safety policies scored every rollout in full, tool calls included, across all 300 GRPO steps behind the final model (4,800 rollouts).
- **Lovable:** The public writeup at https://homeguard-writeup.lovable.app, the front door for the whole submission (3 credits).
- **Firecrawl:** Scraped Home Assistant 2026 documentation corpus indexed into `homeguard_ha/ha_docs_kb.json` for `ha_search_docs`.
- **Hugging Face Jobs & Hub (`H200`):** Cooldown trace generation, 16-step `gen_polish_v1` LoRA training, full held-out + general evaluations, and model/dataset/Space hosting.
- **Mistral AI & Anthropic (dataset build):** Disjoint `train_pool` paraphrasing and gating (`mistral-large-2512`, `mistral-medium-latest`, `claude/opus-sonnet`).

## What it builds on

- `https://huggingface.co/openai/gpt-oss-20b` & `https://huggingface.co/unsloth/gpt-oss-20b-BF16`
- `https://github.com/whitecircle/halo` (v1.3.0 Environmental GRPO & Harmony parsers)
- `https://github.com/home-assistant/core` (`2026.12.0` parity oracle)

## Limits

On 4 completely unseen automation modes (`unseen_patterns`), `pass@1` rises modestly (`7.92% -> 11.67%`, `pass@4` `30.00% -> 41.67%`) primarily due to the 12-turn horizon limit; `hard_window_hvac_pause` scored 0% for both models; `sec_risky_warn_confirm` retains `17.50%` residual violations; `MMLU` sits `2.8 pp` below raw Base (`77.6%` vs `80.4%`, though `+4.8 pp` above RL Step 300).

## Acknowledgment

- Rules read and accepted by: @soumyacodes007, 2026-12-04
