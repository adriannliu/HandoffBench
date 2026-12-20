# `llmio` Handoff Language Ideas (Early Brainstorm)

> **Status: Rough notes / ideation only.** Captured on 2026-12-19 from HandoffBench’s early pilot findings ([`docs/findings.md`](findings.md)). Nothing here is a finalized spec or tested treatment yet. Planned as post-P5 exploration (`D5` / `F1` in [`docs/next-steps.yaml`](next-steps.yaml)).

## Core design problem

HandoffBench’s pilots showed that JSON and plain English fail in opposite ways:

1. **JSON bloats on clutter:** copies injected distractors almost verbatim (99/100 notes on `gpt-oss-120b`, 87/100 on Sonnet), inflating token cost.
2. **Prose drops provenance and blurs status:** where a fact came from vanished fastest (~half gone by hop 5 in prose), and subtle distinctions (rule vs preference, assumption vs fact, open question vs decision) drift across paraphrases.
3. **Mid-chain decisions lock in mistakes:** in `work_then_handoff`, 29 of 48 wrong fields in failed chains were decided mid-chain and trusted blindly by later agents.
4. **Strict syntax breaks:** models wrap JSON in Markdown fences (Sonnet: 0.25 strict vs 1.00 recovered decision on v2 hop 0), misspell keys (`escalate` → `elevate`), emit invalid JSON syntax (Llama 3.3 ~1/3 of replies), or mangle literals (ASCII hyphen → U+2011 nonbreaking hyphen in `HB010`).

The goal for `llmio` is **not** to beat JSON at pure copying (JSON already holds 94–99% in plain relay). It is to get **high retention per token** while filtering junk, keeping sources and status intact, and making mid-chain decisions auditable.

---

## Five Candidate Design Directions

### 1. The Micro-Ledger (compact typed lines)

One claim per line, tiny prefix tag for status, inline source, zero nested braces or JSON escaping.

```text
! [policy#eu-4]   data_region = eu-west-1
~ [pm-slack]      prefer_cheaper_region = true
^ [ops-note]      peak_rps <= 500
? [eng-sync]      capacity_verified (open)
@ [ci-bot]        artifact = `reports/final-v2.csv` @ `b7c9`
> [hop2 | via !1] choose_region = eu-west-1
- [dropped: 14]   unrelated Q3 hiring / office notes
```

- **Strengths:** Very token-efficient; glues source and status to every fact; leaves an explicit pruning receipt (`dropped: 14`); keeps mid-chain decisions (`>`) visually separate from source facts (`!`).
- **Risks:** Models may drift on cryptic sigils over many hops (keep the symbol set to ~5 max, or swap sigils for 1-word tags like `RULE`, `PREF`, `ASSUME`, `OPEN`, `DEC`).

### 2. Two-Zone “Pin + Digest” (hybrid kernel + prose)

Split the handoff into a tiny **locked kernel** copied nearly verbatim and a **compressible English digest** that summarizes and strips noise.

```text
[LOCKED]
- RULE: data_region must be eu-west-1 (src: policy#eu-4)
- ARTIFACT: `reports/final-v2.csv` rev `b7c9` (src: ci-bot)
- OPEN: capacity_verified? (src: eng-sync)

[WORK — draft decisions, verify against LOCKED]
- hop2: choose_region = eu-west-1

[DIGEST]
PM prefers lower cost, but EU residency rules out us-east-1.

[DROPPED]
14 unrelated notes (hiring, snacks, office move).
```

- **Strengths:** Plays to existing LLM strengths (copying a short checklist + summarizing prose); minimal new syntax to teach.
- **Risks:** An agent might demote a critical rule into `[DIGEST]`, or bloat `[LOCKED]` until it behaves like JSON.

### 3. Delta-Card (immutable source vs mutable work)

Explicit firewall between **inherited ground truth** and **agent-authored conclusions**, with `depends:` links so downstream agents can audit earlier work.

```text
FACTS:
  F1 [RULE | policy#eu-4] data_region = eu-west-1
  F2 [PREF | pm-slack]    minimize_cost = true
  F3 [ASSUME | ops-note]  peak_rps <= 500
  F4 [OPEN | eng-sync]    capacity_verified?

WORK:
  D1 [hop2 | depends: F1, F2] choose_region = eu-west-1 (overrides F2)

PRUNED:
  14 unrelated items (not cited by any F or D)
```

- **Strengths:** Directly attacks `work_then_handoff` error lock-in; later agents see who made `D1`, what it relied on, and can override it without mutating `F1`.
- **Risks:** Local IDs (`F1`–`F4`) can drift or get renumbered across hops (though short sequential tags are easier than UUIDs).

### 4. Annotated English (prose + inline tags)

Normal readable English with lightweight inline bracket tags on every load-bearing claim.

```text
We must host data in eu-west-1 [RULE | policy#eu-4]. PM would prefer a
cheaper region [PREF | pm-slack]. Peak load is estimated under 500 rps
[ASSUME | ops-note], and capacity is not yet verified [OPEN | eng-sync].
Hop 2 tentatively selected eu-west-1 [DEC:hop2 | via policy#eu-4].
```

- **Strengths:** Zero parsing friction; most readable for both humans and LLMs; naturally drops unrelated chatter.
- **Risks:** Tends to expand wordily; models may lazily drop the `[TAGS]` (especially provenance) over 4–5 hops.

### 5. Literal-Shielded Key/Value Spec

Stripped-down flat key/value lines focused on **exact-value survival** (numbers with units, paths, hashes, enums).

```text
UNIT: data_region | type=RULE | val=eu-west-1 | src=policy#eu-4
UNIT: timeout     | type=RULE | val=1250 ms   | src=sla-doc
UNIT: artifact    | type=ART  | val=`reports/final-v2.csv`@`b7c9` | src=ci-bot
```

- **Strengths:** Trivial to parse forgivingly; avoids unit/type ambiguity (`1250 ms` vs `1250.0`); resists key renames and character mangling.
- **Risks:** Clunkier for narrative reasoning; slightly heavier per item under tight token budgets.

---

## Cross-Cutting Principles (worth keeping in any variant)

1. **Explicit pruning receipts** (`dropped: N — topics`) so models have clear permission to discard distractors without feeling like they omitted something.
2. **Literal shields (backticks)** for brittle values (IDs, file paths, git revisions, numbers + units) to resist paraphrasing and Unicode drift.
3. **Hard wall between source facts and agent decisions** (`by:hopN`) so bad mid-chain calls do not silently turn into established facts.
4. **No silent modality promotion:** forbid turning preferences (`PREF`), assumptions (`ASSUME`), or open questions (`OPEN`) into binding rules (`RULE`).
5. **Forgiving syntax, zero boilerplate:** no trailing commas, no deep nesting, no mandatory quotes; tolerate surrounding prose or code fences during parsing.

---

## How to evaluate `llmio` later

- **Stress tests that matter:** `work_then_handoff`, `budgeted_summary` (`0.1x`–`0.25x`), and `distractor_injection` (skip pure `relay` as the headline comparison).
- **Metrics:** Probe retention (especially **provenance** and **modality**), **tokens/cost per hop** (retention per token), and strict vs recovered decision accuracy.
- **Reliability:** Run **multiple repeats** (single 10-task cells swung by ~3 tasks at temperature 0 on Bedrock).
