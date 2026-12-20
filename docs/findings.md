# HandoffBench Findings (Unfinished / Pilot Stage)

> **Status: Very unfinished.** All results below come from single-repeat pilots, smoke runs, and pre-registered preparations. The 14,400-chain main stability experiment ([`experiments/bedrock-p5-main.json`](../experiments/bedrock-p5-main.json)) was launched on 2026-12-07 and **did not complete**. Independent human validation (P4.5) was **declined** and has not been performed. **Do not treat anything here as established model or format rankings.** Raw run artifacts live in local `runs/` (gitignored, not committed).

## At a glance

- **Pure relay saturates:** Even in the harder 30–150-unit v2 corpus, single-hop JSON `relay` stays near ceiling (0.95–1.00 decision success).
- **Strict JSON checks mislead across models:** `us.anthropic.claude-sonnet-4-6` wraps execution JSON in Markdown fences despite prompt instructions (v2 hop 0: **0.25 strict** vs **1.00 recovered decision** success). Never compare models on strict syntax alone.
- **v2 tasks eliminate no-context guessing, mostly hold up under ablation:** `objective_only` success is **0/20** across all three tested models (`openai.gpt-oss-20b-1:0`, `openai.gpt-oss-120b-1:0`, `us.anthropic.claude-sonnet-4-6`). After rewriting 11 initially leaky scenarios (`task_version` 1.1), `critical_ablated` solves dropped to **5/33** (`HB102`, `HB109`, `HB118` still partially solvable).
- **Hop pressure separates behaviors:**
  - `work_then_handoff` causes the steepest decision drop: pooled prose decision success at hops 1/3/5 falls to **24/29, 18/28, 19/30** (vs **23/24, 23/28, 23/27** for `relay`), with **29 of 48** wrong fields in failed chains locked in by an earlier mid-chain agent.
  - `budgeted_summary` only binds at **0.1x** (for gpt-oss JSON, median 1.3–1.7x budget) and **0.05x** (all except Sonnet prose at ~0.9x); decision loss stays modest (hop-5 pooled **0.93** at 0.25x, **0.90** at 0.1x, **0.86** at 0.05x).
  - `distractor_injection` barely moves decisions (JSON **21/21** at hop 5), but JSON carries injected noise forward (`gpt-oss-120b` keeps **99/100** and Sonnet **87/100** injected messages by hop 5) while prose drops nearly all of it, inflating JSON token cost.
- **Probes expose hidden semantic loss:** Reading all 5,179 recorded v2 pilot handoffs with fixed readers (`us.meta.llama3-3-70b-instruct-v1:0` and `mistral.mistral-large-3-675b-instruct`) gives pooled probe retention of **0.85 / 0.80 / 0.75** at hops 1/3/5 despite ~0.90 hop-5 decision success. At hop 5, JSON holds ~**0.84** vs prose **0.67–0.68**; **provenance** is lost most (prose hop 5: **0.46–0.49**).
- **Single-repeat Bedrock runs have high variance at temperature 0:** Identical 10-task, 1-repeat cells swung by **~3 tasks** between runs (e.g., Sonnet prose 0.25x hop 5 scored **0.6** in the first budget pilot vs **0.9** in the tight-budget pilot).
- **Reasoning-token truncation:** `openai.gpt-oss-20b-1:0` shares its output cap with reasoning tokens, truncating **38/240** chains at 16,384 tokens and **19/180** chains at 32,768 tokens.

---

## Chronological Findings

### 1. Initial v1 Pilots & Five-Format Baseline (Sept 2026)

- **Initial AWS pilot (`runs/aws-pilot-20260928-complete`):** 180 chains (`gpt-oss-20b`, `gpt-oss-120b`; JSON, YAML, Markdown; hops 1/3/5; 10 v1 tasks; `serialized-v1`).
  - All 720 API calls succeeded and all 540 handoffs parsed (347,028 input / 281,698 output tokens).
  - **177/180** final states retained all registered values, types, and references; the 3 exceptions were `HB007` (`gpt-oss-20b`, YAML) renaming `escalate` to `elevate` at hop 1.
  - Initial execution was **159/180** due to a benchmark bug in `HB008` v1.0 (18 false failures where the verifier required literal `backup_verified` without specifying it). After fixing `HB008` to v1.1 and rerunning those 18 chains (`runs/aws-pilot-corrected`), composite execution was **177/180 (98.3%)**.
- **Five-format `id-free-v3` smoke & full run (`runs/five-format-smoke-v2`, `runs/five-format-smoke-v3`, `runs/five-format-full-v3`):**
  - First `common-source-v2` smoke (`five-format-smoke-v2`, 20 chains) passed 20/20 execution, but prose surface compliance failed (**1/8** passed; benchmark IDs leaked). Removing IDs in `id-free-v3` (`five-format-smoke-v3`, 20 chains) gave **8/8** prose surface compliance (`surface-v3.1`), 20/20 execution, and 20/20 valid semantic evaluations.
  - Full `five-format-full-v3` (300 chains: 10 v1 tasks × 5 formats × 1/3/5 hops × 2 gpt-oss models, 1 repeat): **291/300 (97.0%)** passed end-to-end; 299 executions were scored (one prose chain stopped after an empty response).
  - Flat ceiling across hops (~1.0 retention for structured formats); only visible slope was `gpt-oss-20b` freeform prose (0.89 → 0.67 → 0.62 on 6–8 scored tasks per point).
  - Evaluator v0.4 (run on `gpt-oss-120b`, same family as tested models) scored only **216/299 (72.24%)** states: 56 timeouts and 3 expired-signature errors (confounded by laptop clamshell sleep), 21 claim-accounting failures, 2 invalid span citations, and 1 empty extraction.
  - Failure audit exposed task/harness bugs fixed in v1.1 / runner 3.1: `HB005` `blocked` ambiguity, `HB004` `1250.0` vs `1250` representation sensitivity, `HB007` `escalate` typos (`elevate`/`esaclate`), `HB010` U+2011 nonbreaking hyphen and `b7c9`→`b7c2` drift, plus 11 structured parse failures (all 11 still passed execution).

### 2. Guessability Controls — P1 (Sept–Oct 2026)

- **v1 full-context hop 0 (`p1-hop0-gptoss`):** **1.00** decision success on v1 across all formats and both gpt-oss models.
- **v1 `objective_only` (`p1-guessability-gptoss`):** `HB002` achieved **1.0** success from the objective alone on both `gpt-oss-20b` and `gpt-oss-120b` and was flagged for redesign (v1 kept frozen as baseline).

### 3. v2 Corpus, Headroom & Ablation Recheck — P2 (Sept–Oct 2026)

- Built 20 synthetic decision scenarios (`HB101`–`HB120` in `corpora/v2/`) with 30–150 units, all 11 unit types, dense provenance/dependency edges, 4–8 typed output fields, and filtered distractors.
- **`objective_only` guessability (`v2-guessability-gptoss`, `v2-guessability-sonnet46`):** **0/20** success on all three tested models.
- **Single-hop JSON headroom:** **0.95–1.00** decision success across all three models (relay alone remains easy).
- **Critical-unit ablation:** Initial v2 run left **11/20** tasks solvable with `critical_unit` removed. After rewriting those 11 scenarios (`task_version` 1.1) so plausible defaults point to the wrong answer unless overridden by the critical unit, `v2-ablation-recheck` (66 chains) scored **33/33** with full context and **5/33** with `critical_unit` removed (`HB102` on `gpt-oss-20b` and Sonnet, `HB109` on Sonnet, `HB118` on `gpt-oss-120b` and Sonnet). Those 3 remaining tasks have not yet been tightened further.

### 4. Contract vs Decision Diagnosis — P4.3 (Oct 2026)

- `handoffbench.diagnose` separates strict JSON formatting failures (e.g., Markdown fences, surrounding text) from wrong-value decision failures.
- On v2 hop 0, `us.anthropic.claude-sonnet-4-6` fenced most execution outputs despite instructions, yielding **0.25 strict** execution success vs **1.00 decision** success.

### 5. Hop Pressure Pilots — P3 (Oct 2026)

- **First budget pilot (`v2-budget-pilot-resumed`, 720 chains):** At fractions `1.0`, `0.5`, `0.25` of source size, budgets barely bound (handoffs used ~6–59% of budget); the condense instruction itself drove compression. Sonnet prose dropped to 0.6–0.7 decision success by hop 5 while Sonnet JSON stayed at 1.0 and gpt-oss stayed near ceiling. `gpt-oss-20b` truncated **38/240** chains at the 16k output limit, prompting a bump to **32,768**.
- **Tight-budget pilot (`v2-tight-budget-pilot-resumed`, 540 chains, 32k output cap):**
  - Budgets bound at **0.1x** for gpt-oss JSON (median handoff **1.3–1.7x** budget) and **0.05x** for nearly all conditions except Sonnet prose (~0.9x).
  - Pooled hop-5 decision success remained high even when binding: **0.93** (0.25x), **0.90** (0.1x), **0.86** (0.05x), with JSON and prose similar.
  - `gpt-oss-20b` still truncated **19/180** chains at 32k (reasoning runaway); decision made to count truncation as model failure rather than raise the cap further.
  - **Variance finding:** Sonnet prose at 0.25x hop 5 scored **0.9** here vs **0.6** in the first budget pilot (same tasks, model, temperature 0) — ~3 tasks swing per 10-task, 1-repeat cell. P5 selected `[0.25, 0.1]` (dropping `0.05` as mostly budget non-compliance) and requires 3 repeats.
- **Hop-types pilot (`v2-hop-types-pilot-resumed`, 540 chains):**
  - `work_then_handoff` produced the strongest decision drop: pooled prose decision success at hops 1/3/5 was **24/29, 18/28, 19/30** vs **23/24, 23/28, 23/27** for `relay` (`gpt-oss` prose dropped furthest). **29 of 48** wrong fields in failed work chains were fields decided by an intermediate agent and preserved onward.
  - `distractor_injection` barely affected decision accuracy (JSON **21/21** at hop 5), but JSON relayed injected distractors (`gpt-oss-120b` kept **99/100** and Sonnet **87/100** injected messages by hop 5) while prose dropped nearly all of them.

### 6. Probe Questions & Reader-Based Retention — P4.1 & P4.2 (Oct 2026)

- **Probe set (`corpora/v2/probes.json`, v1.1):** 433 closed-form probes (`value`, `modality`, `provenance`) covering all 242 v2 core units; 88 are yes/no choice probes.
- **Reader ceiling & guess floor (`reader-ceiling`, `probe-set` 1.1, `grader` 1.2):**
  - Gold-source accuracy: `us.meta.llama3-3-70b-instruct-v1:0` **1.000**, `qwen.qwen3-235b-a22b-2507-v1:0` **0.994**, `mistral.mistral-large-3-675b-instruct` **0.991**.
  - Empty-handoff guess floor: **0.000** (`unknown` on all probes for all readers).
  - Repeat consistency: 431–432 of 433 answers identical across two gold reads.
  - Grader 1.2 recovered comma-led lines emitted by Llama (~1/3 of replies had invalid JSON syntax), resolving 8,571 false abstentions that initially made Llama look 6 points lower.
- **Pilot handoff readings (`reader-handoffs`, 5,179 recorded handoffs, ~32M input / 2.1M output reader tokens):**
  - Pooled probe retention across hops 1/3/5: **0.85 / 0.80 / 0.75** (identical across Llama and Mistral), exposing substantial loss hidden by ~0.90 hop-5 decision accuracy.
  - By format at hop 5: JSON **~0.84** vs prose **0.67–0.68**.
  - By pressure: JSON stayed **0.94–0.99** under `relay`, `work_then_handoff`, and `distractor_injection`, whereas prose dropped to **0.75–0.77** (`relay`) and **0.61–0.63** (`work_then_handoff`). Under budgets, both formats dropped (hop 5: **0.70–0.75** JSON vs **0.60–0.64** prose) with minimal difference across 0.25x/0.1x/0.05x.
  - By probe kind: **provenance** decayed most (prose hop 5: **0.46–0.49** vs **0.65–0.69** for value and modality).
  - Inter-reader & literal-key agreement: Llama and Mistral agreed on **96%** of probe outcomes; LLM-free `literal-key-v1` (numbers and text only) tracked readers closely (**0.90** vs 0.87–0.88 for numbers; **0.72** vs 0.71–0.72 for text).

### 7. Semantic Evaluator v0.6 & Blind Review — P4.4 & P4.5 (Oct–Dec 2026)

- **Evaluator v0.6 (`calibration/freeze-v06.json`):** Moved v0.5 extraction/alignment prompts to Llama 3.3 70B with fence/trailing-bracket tolerance. Scored **10/10** on `calibration/semantic-holdout-v04.json` and **7/8** on development fixtures (double-counted a promoted preference as mutated). Excluded from P5 main analysis after Bedrock deprecated Llama 3.3.
- **Blind review (`runs/review/blind-v2-small-ai-mistral`):**
  - Manual human annotation was declined by the project lead on 2026-12-07 after 10 initial human labels (`C1021`, `C1053`).
  - An AI-only diagnostic labeling of the 60-case / 300-label packet using `mistral.mistral-large-3-675b-instruct` agreed on **7/10** of the existing human labels and achieved **89.67%** raw agreement (**0.6418** 3-way kappa, **0.7124** retained-vs-not kappa) with the Llama reader (`literal-key-v1`: 83.17% raw over 101 pairs, 0.4361 3-way kappa, 0.8915 retained-vs-not kappa; Mistral reader: 91.0% raw, 0.6894 3-way kappa).
  - **Caveat:** This is an AI-only diagnostic check, not independent human validation or a human self-agreement check.

### 8. P5 Main Experiment Status (Dec 2026 — Unfinished)

- **Reader switch (`docs/p5-preregistration-v2.yaml`):** AWS Bedrock marked `us.meta.llama3-3-70b-instruct-v1:0` as Legacy after account inactivity. Pre-registration was amended on 2026-12-07 to use `qwen.qwen3-235b-a22b-2507-v1:0` as the primary reader after a fresh gold-source preflight passed **431/433 (99.54%)** (`runs/p5-preflight-qwen`).
- **Main run incomplete:** `experiments/bedrock-p5-main.json` (14,400 chains, 3 repeats; estimated ~$983 for chain calls alone excluding probe reading) was launched on 2026-12-07 via `launchd`, but **did not complete** (stalled/blocked by macOS Desktop `.venv` permission errors). No P5 main results, later-date replication, or Mistral sensitivity checks have been completed.

---

## Remaining Open Work

1. Complete (or re-run outside macOS Desktop permission restrictions) the 14,400-chain P5 main experiment, probe reading, 14-day replication, and 20% Mistral sensitivity check.
2. Perform actual human validation of probe keys, holdout cases, and blind handoff labels (and inter-annotator agreement before any publication).
3. Tighten the 3 v2 tasks that remained partially solvable after critical-unit ablation (`HB102`, `HB109`, `HB118`).
4. Complete P6 cleanup (retire legacy `serialized-v1`/`common-source-v2` live paths, surface token efficiency in `summarize.py`, clean up codebase style).
