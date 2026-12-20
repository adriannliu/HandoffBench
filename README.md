# HandoffBench

> **Warning: Very unfinished / paused work-in-progress.**
> This repository is an early, incomplete research prototype. The main 14,400-chain
> stability experiment (`experiments/bedrock-p5-main.json`) has **not completed**,
> independent human validation of probe keys and handoff labels was **declined / not
> performed** (only an AI-only diagnostic check exists), three v2 tasks (`HB102`,
> `HB109`, `HB118`) remain partially solvable under critical-unit ablation, and raw
> `runs/` outputs are local and gitignored. **Do not treat anything in this repo as
> established model or format rankings.**
>
> See [`docs/findings.md`](docs/findings.md) for all pilot findings so far,
> [`docs/llmio-ideas.md`](docs/llmio-ideas.md) for rough `llmio` handoff-language
> brainstorm notes,
> [`docs/p5-preregistration-v2.yaml`](docs/p5-preregistration-v2.yaml) for the
> frozen (uncompleted) P5 plan, and [`docs/next-steps.yaml`](docs/next-steps.yaml)
> for the roadmap.

An experimental benchmark for task semantics surviving multi-agent handoffs.
It measures typed state fidelity and final task execution separately.

## Summary of findings so far (pilots only)

Full details and numbers are in [`docs/findings.md`](docs/findings.md). In brief:

- **v1 & pure relay saturate:** v1 tasks and even single-hop v2 JSON `relay` run near 0.95–1.00 decision success. v1 `HB002` was solvable from the objective alone (`1.0`).
- **v2 tasks eliminate no-context guessing:** `objective_only` success on the 20 v2 tasks (`HB101`–`HB120`) is **0/20** across all three tested models (`gpt-oss-20b`, `gpt-oss-120b`, `claude-sonnet-4-6`). After rewriting 11 tasks, `critical_ablated` solves dropped to **5/33** (`HB102`, `HB109`, `HB118` remain partially leaky).
- **Strict JSON checks mislead across models:** `claude-sonnet-4-6` fences most execution JSON (v2 hop 0: **0.25 strict** vs **1.00 recovered decision** success), so `handoffbench.diagnose` reports both.
- **Hop pressures separate behaviors:** `work_then_handoff` causes the steepest decision drop (pooled prose hops 1/3/5: **24/29 → 18/28 → 19/30** vs **23/24 → 23/28 → 23/27** for `relay`, with **29/48** errors locked in mid-chain). `budgeted_summary` only binds at **0.1x** (gpt-oss JSON) and **0.05x**, with modest decision loss (hop-5 pooled **0.93 / 0.90 / 0.86** at 0.25x / 0.1x / 0.05x). `distractor_injection` leaves JSON decisions at **21/21** but JSON carries injected noise forward (`99/100` on `gpt-oss-120b`, `87/100` on Sonnet) while prose drops it.
- **Probes expose hidden semantic loss:** Reading 5,179 v2 pilot handoffs with fixed Llama 3.3 70B and Mistral Large 3 readers gives pooled probe retention of **0.85 / 0.80 / 0.75** at hops 1/3/5 (despite ~0.90 hop-5 decision success). At hop 5, JSON holds ~**0.84** vs prose **0.67–0.68**; **provenance** is lost most (prose hop 5: **0.46–0.49**).
- **High single-repeat variance & truncation:** At temperature 0 on Bedrock, 10-task 1-repeat cells swung by ~3 tasks between runs (e.g., Sonnet prose 0.25x hop 5 scored **0.6** vs **0.9**). `gpt-oss-20b` reasoning tokens truncated **19/180** chains even at 32,768 output tokens.
- **Unfinished P5 & validation:** P4.5 human validation was declined (an AI-only Mistral review of 60 cases / 300 labels agreed 89.67% raw / 0.6418 3-way kappa with the Llama reader, and 7/10 with existing human labels). Because AWS Bedrock marked Llama 3.3 Legacy, P5 preregistration v2 switched the primary reader to Qwen3 235B (**431/433 = 99.54%** gold ceiling), and the 14,400-chain P5 main run was launched on 2026-12-07 but **did not complete**.

## Run

Requires Python 3.9+ and PyYAML 6. From this checkout:

```sh
python3 -m pip install -e .
python3 -m unittest discover -s tests -v
python3 -m handoffbench.cli --config experiments/smoke.json --output runs/smoke-new
python3 -m handoffbench.cli --config experiments/pilot.json --output runs/pilot --dry-run
```

For live runs, configure `OPENAI_API_KEY` in your local environment, then omit
`--dry-run`. Never put the key in a task, config, or committed file. The direct OpenAI pilot uses pinned GPT-4o mini and GPT-4.1 mini snapshots.
The pilot has 180 independent chains: 10 tasks × 3 formats × 3 lengths × 2 models,
with 540 handoff calls and 180 execution calls. Outputs must use a fresh directory.
Live AWS pilot artifacts are saved under `runs/`; see each run manifest for its exact configuration.

The echo fixture makes no API calls. Its model labels are test conditions, not
models. It copies handoffs and returns an empty execution result, intentionally
failing execution. Passing a transport smoke test says nothing about model quality.

## Canonical state and stable identity

`schemas/task-state.schema.json` defines the portable schema. `core.validate`
additionally enforces unique IDs, the task prefix, and reference integrity.
IDs such as `HB006.U003` identify semantic units independently of their type,
position, wording, or value. Never renumber IDs when editing or deleting units.
Increment `task_version` when modifying a task; manifests hash the entire task.

Each unit has `id`, `type`, readable `content`, a JSON-compatible registered
`value`, and `refs` pointing to provenance/dependency units. The eleven types
are objective, hard_constraint, preference, fact, assumption, decision,
unresolved_question, dependency, acceptance_criterion, artifact, and provenance.
Task files also contain hidden execution verifiers, which are never sent to models.

The first ten tasks cover buried residency constraints, assumption→fact drift,
open questions, numeric units/retries, preference→requirement promotion,
provenance, conflicting evidence, dependencies, decision reversal, and artifact
identity. These are small decision artifacts, not full software execution tasks.

## Controlled protocol

A hop is one model call transferring an inherited state. A 3-hop chain performs
three independent transfers and then a separate execution call. Every call starts
with fresh messages. After the initial seed, agents receive no conversation history, gold state, prior
scores, or answer key. The same model handles every hop within a condition.
Zero-hop runs are supported as direct-execution controls.

Five baselines are implemented: JSON, block YAML, structured Markdown,
freeform English prose (`prose`), and checklist-guided English prose (`guided_prose`).
Markdown uses headings and JSON-literal field values; it is not the prose baseline.
The current prose treatments allow ordinary English, headings, bullets and embedded
examples without imposing a schema. Business identifiers and output field names
are preserved. Benchmark metadata is removed from the shared input. Guided
prose adds a checklist of semantic categories; freeform prose does not. This
compares format/prompt protocols, not syntax alone.

Three explicitly versioned starting protocols are available:

- `serialized-v1`: preserves the original three-format pilot. Each condition starts
  in its own serialization. Prose is rejected under this protocol.
- `common-source-v2`: every condition receives exactly the same canonical JSON
  state on its first hop. Hop 1 includes conversion into the selected format;
  subsequent agents see only the preceding raw output. No extra prose-generation
  call is hidden in setup. Zero-hop controls receive that same canonical source.

- `id-free-v3` (current): every condition receives the same canonical task content,
  with task IDs, unit IDs and schema metadata removed. Reference edges become
  descriptions of the referenced unit (type, content and value), preserving real
  provenance and dependencies. The gold state and its stable IDs stay private to
  evaluation. All fields with business meaning remain intact. Structured outputs
  use the public `units` schema; they get syntax checks but no ID-based retention
  score. The common semantic evaluator scores all five formats.

`experiments/bedrock-five-formats.json` selects id-free-v3 for all five formats.
It has 300 chains and up to 1,200 inference calls before semantic evaluation.
The fixed JSON starting source remains a potential source-format bias; this is
controlled input, not proof of complete format neutrality. Do not pool v1, v2 and v3
runs as the same experimental condition. Summaries reject mixed protocols. Prompts are recorded per format.

### Guessability controls (P1)

`context_conditions` (default `["full"]`) is an experimental factor that removes
inherited state before the first hop:

- `full`: the unchanged task state.
- `objective_only`: only the objective unit (the no-context baseline).
- `critical_ablated`: the task's `ablation.critical_unit` is removed, together with
  any reference edges to it. Each task records the unit and a one-line rationale.
  The critical unit is the only source of the rule or identifier that governs the
  verifier's constraint field.

Execution is still verified against the full task. Reduced-context states are not
handoffs of the gold task, so `handoffbench.evaluate` skips them. Every row
records `context_condition` and `removed_units`, and the manifest lists removed
units per condition and task. Summary groups are keyed by condition. The summary's
`guessability` section reports hop-0 success per task, model and condition, pooled
over formats and excluding provider errors. A task is `flagged_for_redesign` when
its `objective_only` success is at least 50%.

`experiments/bedrock-p1-hop0.json` adds the hop-0 control to the five-format run
(hops 0/1/3/5, 600 chains). `experiments/bedrock-p1-guessability.json` runs the
three conditions at hop 0 (90 chains). It uses one format because, under id-free-v3,
hop 0 gives every format the same payload. Both include Claude Sonnet 4.6 (`us.anthropic.claude-sonnet-4-6`), which
requires the Bedrock IAM and model-access prerequisites in `docs/next-steps.yaml`.

### v2 task corpus (P2)

`corpora/v2/` holds a separate, harder corpus (`corpus_version` 2.0, task IDs
HB101-HB120). The v1 tasks in `tasks/` are unchanged. Runs and summaries refuse
to mix corpora; v1 tasks without the field count as corpus 1.0.

- `scenarios/*.yaml` are hand-authored. Each one holds the answer-bearing units, a
  typed output contract (4-8 fields, each with a type, definition and optional
  allowed values), 2-3 stacked failure modes, the critical unit for ablation,
  and reserved terms.
- `distractors.yaml` is a bank of templates for realistic, unrelated organizational
  context (a generic set plus one set per domain). Distractors may cite other
  distractors but never core units. A rendering that mentions a reserved term or
  output field is discarded.
- `python -m handoffbench.generate` writes `tasks/*.json` and `manifest.json`
  (hashes and per-task statistics). `--check` fails if the committed output is stale.
  Generation is seeded by generator version and task ID, so it is deterministic.

The generator rejects a scenario unless it has:

- 30-150 units, covering all 11 types;
- 4-8 fields, including at least 2 constraint-sensitive ones, where honoring an
  inherited constraint means rejecting the preferred, proposed or earlier answer;
- expected values that match the contract (arrays sorted and unique);
- at least 2 reference edges among the core units;
- a valid critical unit.

Units have stable IDs by authoring order: `U001` is the objective, `U002` the
acceptance criterion, core units start at `U003` and distractors at `U100`.
Everything after the objective is shuffled. Verifiers use `json-number-v1`.
Change a scenario or the bank, never a generated task file, and regenerate.

`experiments/bedrock-v2-guessability.json` (hop 0, three context conditions,
180 chains) and `experiments/bedrock-v2-headroom.json` (JSON, one hop, 60 chains)
check the P2 acceptance criteria. Both set `"tasks": "corpora/v2/tasks"`; `--tasks`
overrides it. Relayed v2 handoffs reach about 11k tokens, so they use
`max_tokens` 16384; confirm in the pilot that no chain ends `output_truncated`.

### Hop pressure (P3)

`hop_types` (default `["relay"]`) makes hop pressure an experimental factor.
`budgeted_summary` requires `budget_levels`, a list of fractions in (0, 1]. Each
budgeted chain gets a token budget of `level` times its source's size, counted in
the chain model's own tokens. The budget is the same at every hop; it never compounds
from the previous hop. The handoff prompt states the budget. Handoffs are relayed
unchanged even when over budget. Each hop records `handoff_tokens`,
`budget_compliant` and `overshoot_ratio`, and summaries report compliance per group.

Bedrock's `CountTokens` is not available here, so tokens are measured as the
provider-reported input tokens of a one-token call containing only the text, minus
the same for a one-character baseline. Measurement calls are logged to
`token-counts.jsonl`, and source sizes to `source-tokens.json`.

Deviation from the plan: the hard output cap stays at `max_tokens` rather than twice
the budget, because gpt-oss reasoning tokens share the output limit. A cap near the
budget would truncate reasoning, not the handoff.

Two more hop types add pressure without a budget:

- `work_then_handoff`: before handing off, each agent determines one output field,
  rotating through the fields in contract order. It records that field as a decision,
  then hands off the updated state. Each hop records `work_field` and its
  `gold_delta`, the expected value, for later per-hop scoring.
- `distractor_injection`: before each hop, `distractor_units_per_hop` (default 20)
  unrelated messages from the distractor bank are appended under a neutral header.
  Messages are seeded by task, hop and repeat, so every model and format sees the
  same noise. They are filtered against the scenario's reserved terms and output
  fields, and this hop type requires v2 tasks.

Hop-0 chains run once, with `hop_type` `none`, because there is no handoff to
pressure. Summary groups and chain identities include `hop_type` and `budget_level`.
Rows from older runs count as `relay`, or `none` at hop 0. `task_ids` in a config
restricts a run to a subset of the task directory.

### Contract versus decision failures (P4.3)

The primary execution score stays strict: the raw output must parse as a JSON object.
`handoffbench.diagnose` also recovers the answer object from code fences or
surrounding text and reports, per summary group:

- `decision_success_rate`: correct after recovery, with every chain as the denominator;
- `contract_failures` and `contract_failure_kinds`: `fenced_json`,
  `surrounding_text`, `unparseable`, `not_object`, `missing_fields` and `type_mismatch`;
- `decision_failures`: parseable but wrong values;
- `constraint_violation_chains`.

The diagnosis is derived from recorded outputs, so `python -m handoffbench.summarize`
applies it to past runs without new calls. In the pilot, Claude Sonnet 4.6 fenced most
answers despite the prompt. Its strict success understates its decisions (v2 hop 0:
0.25 strict versus 1.0 decision), so report both and never compare models on strict
success alone.

### Probe questions (P4.1)

Each v2 scenario has a top-level `probes:` map that gives every core unit 1-3
closed-form questions. A fixed reader answers them from a handoff text (P4.2). Kinds:

- `value`: a stated value, such as a number with its unit, a path, an ID or a yes/no fact;
- `modality`: the unit's status. The answer key comes from the unit type
  (binding requirement, preference, decision, open question, assumption, established fact),
  so authors cannot mis-key it;
- `provenance`: the source, document, ticket or commit behind a unit.

`python -m handoffbench.generate` writes them to `corpora/v2/probes.json`
(`probe_set_version` 1.0, hash in `manifest.json`), never into task files. Adding or
revising probes therefore leaves task hashes and recorded runs valid, and chain models
never see a probe. Probe IDs are `<unit id>.P<n>`, so they apply to every recorded v2 run.

The generator rejects a probe set unless:

- every core unit has 1-3 probes and no probe names a missing unit;
- a choice key is one of at least 2 options, and no option is `unknown`;
- a number or text key is stated in its unit or in a unit it cites or is cited by;
- no question in a task contains another probe's number or text key, so a reader
  can be shown all of a task's probes at once.

`handoffbench.probes.score` grades an answer as `correct`, `wrong` or `unknown`
(abstained). Text and choices match exactly after case, whitespace and punctuation
normalization, against the key or its `accept` variants. Numbers compare as numbers
(`52,428,800` and `three` both parse). The set has 433 probes: 158 value-choice
(88 of them yes/no), 72 value-number, 58 value-text, 118 modality and 27 provenance.
Yes/no and other choices can be guessed, so P4.2 must measure the reader's no-context
guess rate next to its gold-source ceiling.

### Probe reader (P4.2)

`python -m handoffbench.reader` has a fixed reader model (`probe-reader-v1`, temperature 0)
answer a task's probes from one handoff text in one call. Its answers are graded with
`probes.score`. Sources are `--gold` (the hop-0 source, which gives the ceiling), `--empty`
(no handoff, which gives the guess floor) and `--run DIR` (every recorded hop, so no new chains
are needed). Readings append to a JSONL file. Rerunning the same command resumes, and
throttled calls are waited out. `--regrade` re-applies grading to stored replies, and
`--summarize` prints accuracy per reader, source, model, format, hop type and hop.

Readers are Llama 3.3 70B (primary), Mistral Large 3 (sensitivity) and Qwen3 235B (backup).
Their gold ceilings are 1.000, 0.991 and 0.994, and every reader answers `unknown` to an
empty handoff. `--reader literal-key-v1` is an LLM-free secondary metric for number and text
probes: a key counts as retained if the handoff states it. On the pilot handoffs it tracks
the readers closely (number 0.90 versus 0.87-0.88, text 0.72 versus 0.71-0.72). It cannot
grade choice probes. It over-credits a number that appears in another context, and it
misses paraphrases.

Calls use temperature 0 and a shared output-token ceiling. This is a preservation
baseline, not a compression benchmark. Format overhead is part of the treatment.
Context pressure and equal-byte budgets should be separate experiments.

The harness forwards raw responses without repairing or canonicalizing them.
Invalid state outputs are logged and still passed to the next agent and executor.
Provider failures stop that chain; they are not recorded as semantic losses.
There are no automatic retries or hidden repair calls. `workers` controls concurrent
independent chains (default 1). Set `resume_from` to a previous run directory to
import completed chains into a new output directory without repeating them.
Resume checks task hashes, prompts, and experimental settings and archives the
source manifest. In-flight calls interrupted before chain completion may incur
usage not captured in the saved results; billing is authoritative.
All completed chains are flushed to disk as they finish.

## Metrics and interpretation

For each valid hop, scores are computed against gold and against the previous
valid state when available. Let G be gold IDs and O be observed IDs:

- Retention: units with matching ID, registered value, type, and reference set / |G|.
- Drop rate: |G − O| / |G|.
- Mutation: shared IDs with changed registered value / |G|.
- Hallucination: new IDs / |O|; zero for an empty observed state.
- Type change: shared IDs with changed semantic type / |G|.
- Reference changes and content changes: explicit ID lists for audit.
- Constraint violations: failed hard-constraint output fields / designated fields.
- Task success: all expected execution fields match with correct JSON types.
- Tokens per hop: provider-reported prompt/completion usage, including metadata
  for cached tokens when supplied. Fixture token usage is null, never estimated.

These categories can overlap. Exact JSON value matching ignores object key order
but preserves numeric representation, list order, and value types. A changed ID
counts as a drop plus an addition even if its meaning is unchanged. Changed content
is logged, but **not semantically judged**: paraphrases and contradictions in prose
cannot be distinguished deterministically by this version. Thus “semantic
retention” currently measures registered-value retention, not complete natural
language fidelity. The readable content may carry details beyond the value;
execution checks provide a separate, limited behavioral probe.

Malformed outputs (including dangling refs) have no semantic score. Report their
frequency alongside valid-output metrics; do not silently discard them or call
them zero retention. Invalid execution output fails task success, with unknown
constraint-violation rate. Provider errors must be reported separately. A missing
execution field is a verifier failure. Extra execution fields are ignored.

## Reproducibility milestone

`manifest.json` records config, exact prompts, task/code hashes, Python version,
and timestamp. `tasks.json` archives the task corpus. `results.jsonl` preserves
all inputs, raw outputs, usage, model snapshot, response ID, finish reason,
provider fingerprint where available, and per-hop scores.

The one-repeat pilot tests viability only. For stability work, add hop 0 and run
at least three independent repeats per condition. Pair comparisons by task;
bootstrap over tasks (not correlated hops), report intervals, parse-failure and
execution-success rates, and check that ranking and curve direction survive
repeat runs. Pre-register thresholds before inspecting live results. Temperature
0 and pinned snapshots reduce variability but do not guarantee determinism.
Ten synthetic tasks are insufficient to establish general format superiority.
Use `python3 -m handoffbench.summarize RUN_DIRECTORY` for grouped descriptive
metrics in `summary.json`. Inferential statistics remain future work.

## AWS credits and Amazon Bedrock

The AWS pilot uses `experiments/bedrock-pilot.json` with OpenAI's open-weight
`openai.gpt-oss-20b-1:0` and `openai.gpt-oss-120b-1:0`. These are different models
from GPT-4.1; results must retain their exact model and provider labels.
The adapter uses AWS Bedrock Converse, not a proxy to api.openai.com.

```sh
python3 -m pip install -e '.[aws]'
python3 -m handoffbench.cli --config experiments/bedrock-pilot.json --output runs/aws-pilot --dry-run
```

Authenticate using your normal AWS profile/SSO or credential chain. Set
`aws_profile` in the config or `AWS_PROFILE` in the environment if needed.
The example region is `us-west-2`; confirm model availability and account access
there before running. The role needs `bedrock:InvokeModel`. Omit `--dry-run`
once configured to run 180 chains / up to 720 AWS-billed inference calls.
Credentials are never written into the manifest. No AWS resources are provisioned.

[AWS documents these OpenAI models](https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-openai.html)
and [the Converse interface](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_Converse.html).
[AWS Activate credits cover third-party Bedrock model usage](https://aws.amazon.com/aws-startups/learn/aws-activate-credits-now-accepted-for-third-party-models-on-amazon-bedrock/).
Check the specific credit's eligible services and expiration in AWS Billing;
a credit balance alone does not establish eligibility for every usage type.
The `handoffbench` AWS profile was verified with live access; both
configured models passed live connectivity tests. Credit eligibility has not
been verified through AWS Billing.

## Initial live pilot caveat

Task HB008 v1.0 requested a blocker description but its verifier required the
exact string `backup_verified`. Valid descriptions such as “backup verification
failed” therefore failed the original execution check. Preserve these original
scores for audit, but do not interpret them as model errors or use them to rank
models. HB008 v1.1 now explicitly requires the dependency identifier. The live
pilot loaded v1.0 before this fix; its archived `tasks.json` is authoritative.
A new experiment is required to measure behavior under the corrected task.

For an optional static figure after summarizing the pilot:

```sh
python3 -m pip install -e '.[plots]'
python3 -m handoffbench.plot runs/aws-pilot-20260928-complete
```

The plotting command derives task counts and repeats from the run snapshot and
labels the HB008 caveat only for the affected task version. It produces PNG and SVG figures in the run directory.

### Corrected pilot report

`runs/aws-pilot-corrected/` replaces the 18 HB008 v1.0 conditions with fresh,
end-to-end HB008 v1.1 runs. All 18 corrected cases passed. Combined with the
unchanged 162 original cases, execution success is 177/180. The report records
source runs and hashes; it is a composite correction, not an independent repeat.
Original artifacts remain in `runs/aws-pilot-20260928-complete/`.
Plot captions now derive the defect warning from the archived task version.


## Plain-English baselines and shared semantic evaluation

Run all five formats using the same initial state and the corrected task corpus:

```sh
python3 -m handoffbench.cli --config experiments/bedrock-five-formats.json --output runs/five-formats --dry-run
# Omit --dry-run to execute the experiment.
```

The prose formats have no deterministic state parser. Their direct retention is
**not applicable**, never zero or a parsing failure. Execution uses the same final
prompt and task verifier as the structured conditions. Versioned surface diagnostics flag leaked benchmark IDs, empty output and
whole-document structured serialization. Headings, bullets and embedded JSON
examples are allowed under v3. V2's old restrictions remain available for historical
runs. These heuristics do not certify full style or instruction compliance. Noncompliant
responses remain in the chain and in the results; there is no repair or retry.

For comparable semantic scores, run the **same offline evaluator on every format**:

```sh
python3 -m handoffbench.evaluate --run-dir runs/five-formats --config experiments/semantic-evaluator.json --output runs/five-formats-evaluation
python3 -m handoffbench.summarize runs/five-formats --evaluation-dir runs/five-formats-evaluation
python3 -m handoffbench.plot runs/five-formats
```

Evaluation defaults to every returned hop; `--final-only` evaluates final states
only. A zero-hop chain is evaluated on its initial source. Two evaluator calls per
state are budgeted: the first extracts typed atomic claims **without gold**, citing
numbered source spans; the second aligns those claims with gold units. Spans are
lossless slices of at most 320 Unicode characters, split at whitespace when
possible. Their IDs and offsets are generated by the harness and never enter the
agent chain. The harness retrieves exact evidence text from validated span IDs;
the model no longer has to reproduce quotations or escape characters.
The aligner receives no hidden execution answers. Neither evaluator sees the
experimental model/format label in its prompt, although formatting itself remains
visible. Both passes use the fixed evaluator model in the evaluator config.

With the full 300-chain, 1/3/5-hop experiment, all-hop evaluation adds up to 1,800
calls (600 for final-only). Evaluator token usage and errors are reported separately
from handoff/execution usage. There are no automatic evaluator retries. Source
hashes prevent attaching an evaluation to a different run, and source results are
never rewritten. Each evaluation includes its prompts, raw responses and evidence.

The summary uses separate `assisted_*` fields. Retention requires equivalent
propositional content, matching semantic type, and preserved reference relationships.
Drops, mutations, type changes, missing references, and uncertainty are tracked.
Type/modality drift and lost reference links are assessed separately from factual
value changes. Unsupported extra extracted claims contribute to assisted
hallucination rate; its denominator is **extracted claims**, unlike the deterministic
new-ID metric. Unassessed claims are reported separately. These denominators and
methods are not interchangeable. Missing or invalid evaluator output has no score.

The plot uses assisted retention for **all** formats when an evaluation is attached.
It refuses to plot a mixed prose/structured retention comparison without that common
evaluation. Deterministic structured scores are still retained in the summary.

### Evaluator calibration and current limits

```sh
python3 -m handoffbench.evaluate --fixtures calibration/semantic-fixtures.json --config experiments/semantic-evaluator.json --output runs/calibration
```

Since v0.6 (2026-10-13) the evaluator runs on Llama 3.3 70B, outside every tested model family. It uses the v0.5 prompts and tolerates a wrapping code fence and stray trailing brackets. It scores 10/10 on the frozen holdout (`calibration/freeze-v06.json`) and 7/8 on the fixtures. It also marks a promoted preference as mutated, a double count the prompt forbids. Earlier v0.3-v0.5 runs used `openai.gpt-oss-120b-1:0`.

The eight labeled fixtures cover paraphrase, numeric corruption, missing questions,
assumption-to-fact drift, preference promotion, added facts, provenance loss, and
conflicting evidence. They are **agent-authored development fixtures, not independent
human annotations or a held-out validation set**. Their labels and review status
are explicit. Prompt iterations are versioned and earlier calibration artifacts
are preserved. Fixture agreement is a development check, not an accuracy claim.

This evaluator is experimental: valid span references establish source location, not
entailment; claim extraction can omit meaning, and alignment/type judgments can
be wrong. Up to v0.5 the evaluator was a member of a tested model family, which created
possible self-preference bias; v0.6 moved it to Llama 3.3 to remove that. Independent human annotation, a held-out corpus,
and ideally evaluator-model sensitivity tests are required before ranking formats
with assisted semantic scores. Execution fidelity remains independently testable.

The first live implementation check is documented in
`runs/five-format-smoke-v2/IMPLEMENTATION-NOTES.md`: 20/20 execution passes,
17/20 successfully evaluated semantic states, and 8/8 development-fixture
agreements with evaluator v0.3. Prose surface compliance was only 1/8; raw
outputs are retained and this is not treated as a successful format-quality
validation. The full five-format matrix has not been run.


## Revised protocol validation (v3 / evaluator 0.4)

`calibration/semantic-holdout-v04.json` is a fresh, agent-authored holdout covering
all five formats with intact and deliberately damaged statements (numeric change,
missing constraint, added fact). The evaluator and corpus hashes were frozen in
`calibration/freeze-v04.json` before the run. All ten cases matched their expected
labels without further prompt tuning. This is not independent human validation;
the intentionally simple holdout does not represent the full difficulty range.

The 20-chain v3 smoke test is in `runs/five-format-smoke-v3/`. Execution passed in
20/20 cases. No benchmark IDs were leaked. All eight prose outputs pass surface
checker `surface-v3.1`; the initially stricter code-block warning incorrectly
flagged embedded JSON examples and was corrected without changing the prompts or
responses. Historical per-event warnings remain in the raw results. Summaries
recompute the current versioned diagnostic from those raw outputs. Evaluator
scores and original responses are never retroactively repaired.

### Blind probe review (P4.5)

The project lead declined further manual labeling on 2026-12-07. An AI-only
diagnostic review of the reduced 60-case packet is at
`runs/review/blind-v2-small-ai-mistral/`; it must not be described as human
validation or self-agreement. The original human labels remain in
`runs/review/blind-v2-small/`.

`python -m handoffbench.blind_review export` samples recorded handoffs, stratified by model,
format, pressure and hop. By default it keeps the P5 design: hops 1, 3 and 5, and budget levels
0.25 and 0.1. Model, format, hop and run go into `DO-NOT-OPEN-key.json`; cases get random IDs
and a shuffled order. For each case, the reviewer sees the handoff text and up to 8 probes
(every probe kind represented) with their answer keys. In `labels.csv`, the reviewer marks each
probe `retained`, `contradicted`, `absent` or `unclear`. Reader and evaluator outputs are never
shown. `relabel` draws a random 20% of cases with new IDs for the self-agreement pass, and
`score --readings ... [--relabeled ...]` reports agreement with each reader and the reviewer's
self-agreement (raw, three-way kappa, and retained-versus-not kappa). The reviewer authored the
tasks, so these are single-expert labels.

```sh
python -m handoffbench.blind_review export --run runs/<run> --output runs/review/blind-v1
python -m handoffbench.blind_review relabel --packet runs/review/blind-v1 --output runs/review/blind-v1-relabel
python -m handoffbench.blind_review score --packet runs/review/blind-v1 --readings runs/<readings>.jsonl --relabeled runs/review/blind-v1-relabel
```

### Independent review workflow

The review packet includes source text, provisional reference atoms, extracted
claims with source spans, and empty human annotation fields. A reviewer must
check reference atoms against the text, map each extracted claim to those atoms,
mark unsupported/unassessed claims, and independently annotate gold-unit outcomes.
The scorer measures extraction omissions, unsupported extractions, false aligned
claims, and agreement with reviewed outcomes. It refuses to report validation
when no cases have an explicit independent-human review declaration. Declaration
fields record reviewer attestation; the tool cannot authenticate reviewer identity.

```sh
python3 -m handoffbench.review_packet export --fixtures calibration/semantic-holdout-v04.json --calibration runs/semantic-holdout-v04/calibration.json --output runs/review-packet.json
# A human completes the packet before this command can produce validation results:
python3 -m handoffbench.review_packet score --packet runs/review-packet.json --output runs/human-review-results.json
```

A ready packet is at `runs/semantic-holdout-v04/human-review.json`. No human
annotations have been supplied. Strong semantic-comparison claims remain gated
on this review and broader held-out evaluation, not merely parsing success.

The final v3 smoke check produced valid semantic evaluations for all 20 states,
with no citation/schema failures, and all 20 executions passed. Results and limits
are in `runs/five-format-smoke-v3/VALIDATION.md`. These are pipeline checks;
independent human validation remains pending.

### Failure fixes: runner 3.1 and semantic evaluator 0.5

Use the project virtual environment for live runs; the system AWS SDK may be too
old to recognize reasoning response blocks:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e '.[aws,plots]'
.venv/bin/python -m unittest discover -s tests -q
```

Both live CLI entry points prevent **idle sleep** on macOS while running and
release the assertion afterward. This cannot prevent lid-closed sleep: keep the
lid open or use an always-on host. Set `prevent_idle_sleep: false` to opt out.
Every model request records an attempt ID, stage, start/end UTC timestamps,
wall/monotonic elapsed time, stop reason or error, and a possible clock/suspend
change diagnostic. The diagnostic is best-effort: it cannot detect every suspend
or distinguish suspension from a clock adjustment.

Handoff/execution requests remain single-attempt. Empty or token-truncated
responses stop the chain immediately as `empty_output` or `output_truncated`;
they are never relayed as the next agent's input. Summaries distinguish output
failures, provider failures, scored-execution success, and end-to-end success.

The evaluator config now allows at most three attempts per extraction/alignment
request for recognized transient transport failures, including expired request
signatures. Each retry issues a fresh signed request, retains previous attempt
errors, and uses bounded backoff. Authentication/permission failures and invalid
model outputs are not retried. Summaries count transport attempts and recoveries
separately; successful-response token totals cannot account for usage hidden by
a failed request.

Evaluator **0.5** replaces the three loosely coupled claim lists with an explicit
`claim_assessments` disposition for every observed claim. Validators reject missing,
duplicate, unknown, or contradictory dispositions and invalid citations. The raw
response is saved; validated assessments also retain the normalized form used by
review tooling. The old 0.4 alignment parser remains available for explicit offline
replay. No old scores are silently repaired. Version 0.5 needs fresh live and
independent human validation; the 0.4 holdout result does not validate it.

HB005 **1.1** defines `blocked` as true only when no feasible option exists. HB004
**1.1** uses verifier policy `json-number-v1`: equivalent numeric representations
are accepted, but booleans, strings, nonfinite values and unequal numbers are not.
Archived tasks without this policy retain legacy exact serialized comparisons.
Runner/prompt **3.1** permits multiline JSON field values in structured Markdown;
malformed JSON and schema errors are still rejected. Cross-version resume is
rejected. Do not pool runs across these task/prompt changes.

To evaluate existing handoffs using the new evaluator, use a **new** output path:

```sh
.venv/bin/python -m handoffbench.evaluate --run-dir runs/five-format-full-v3 --config experiments/semantic-evaluator.json --output runs/five-format-full-semantics-v05 --final-only
```

This evaluates the archived handoffs against their archived task states. It does
not apply new task wording to old handoffs, repair handoffs, or rerun execution.
New task/prompt/budget configurations require a separate generation experiment.
