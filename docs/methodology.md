# Methodology

How tracks are scored, what "deferred" means, and the cost model.
Source of truth: `docs/plan/02-architecture.md`; schemas in
`packages/schema`, enforced by `bun run validate`.

## Tracks and metrics

A track is a task × input modality (`catalog/tracks.yaml`); each has its
own suite collection (`suites/<track>/…`), run collection
(`runs/<track>/…`) and lake output (`build/<track>.runs.json`). Metrics
are never averaged across tracks.

| Track | Primary | Secondary |
|---|---|---|
| decision / classify | accuracy | Brier, ECE (10-bin, Guo 2017), p50/p95 latency |
| ner / relation | span micro-F1 (strict) | partial F1 (overlap > 0, greedy IoU), per-label F1 |
| typed-extract / schema-extract | field-value accuracy | p_null honesty, offset grounding |
| rerank | nDCG@k, MRR | — |

The table includes planned metrics. In the current decision pools,
rerankers receive the input text as the query and each label as a document.
The maximum score selects the label. Hosted reranker confidence is the
winner's softmax share of the returned relevance scores. This is a
derived confidence, so interpret ECE separately from native choice
probabilities. New direct reranker adapters require complete rankings.
Typed extraction is scored on `typed-extract/fields-v2`, one point per field.
Text and dates must match exactly and numbers by value. A field the document
leaves out must come back empty. ScaleDown Extract takes text fields only, so
it cannot run this suite.

The decision track's calibration metrics are computed per run by the
lake (`packages/lake/src/calibration.ts`) from the `prob` / `probs`
stored on each item: Brier is the mean per-item multiclass Brier and
needs the model's full option distribution; ECE is the 10-bin expected
calibration error on the picked label's own probability. A stored
distribution counts only when its labels match the requested options, its
values lie in [0, 1], and its mass is within 0.01 of 1. New choice records
store the requested labels in `choice_options`. Earlier records with a
distribution use its stored labels. Calibration stays tied to the run when
suites change. Runs without stored probabilities carry `null` and are left
out of the README's calibration table. The board's model pages also show
both metrics.

Cost per item, latency and failure rate apply to every track. Local
latency is the runner's server-measured `compute_ms`; hosted latency is
client-side around the adapter call, with the provider's own usage block
recorded per item. Runs marked `import:v2` were collected
outside the bench command and carry no token usage.

## NER scores

The board reports strict span micro-F1 as `2TP / (2TP + FP + FN)` across
the corpus. Each label and both half-open Unicode code point offsets must
match. Overlap F1 uses one-to-one matches with the same label, highest
IoU first. Undefined ratios are blank. Only complete, valid span outputs
for the recorded suite hash enter the ranking. The historical document
exact rate counts whole span sets that match. Summary imports retain this
rate without a span score. Relation outputs cannot establish a span score.

## Proposed v2

The [v2 design](plan/06-benchmark-v2.md) includes draft questionnaires,
offline review and historical reuse checks. Retained-subset scores remain
separate from the live board.

## Suites

Suites are versioned pools of parallel items (`same item_id in every
language file`), hashed by `sha256(suite.yaml + items/*)`; the hash is
recorded on every run, so editing a suite never rewrites history. The
canary suites (~24 items, all languages) are the cheap scheduled
nerf-detector; full pools run on arrival or on request.

## Runs

`runs/` is append-only (CI-enforced by `scripts/check-append-only.ts`).
A run's identity is the tuple
`model · version · provider|machine+runtime · suite@hash · params ·
bench version · git sha · started_at` — rebenching adds history points,
never overwrites. Aggregates are build outputs (`bun run lake`), not
data.

### Hosted availability

[Hosted routes](hosted-providers.md) retain their run history after a
delisting or sunset. The benchmark records deployment-specific request
settings in `params`. A partial run keeps its error rows. Failed and
deferred runs cannot displace a scored result for the same suite.

### Deferred

A deployment declares `requires: {vram_gb, ram_gb, accel}`. When the
target machine does not meet it, or the runner is unreachable, the bench
writes a run with `status: deferred` and the reason — "what unlocks when
the GPU box exists" is a query over deferred runs, not a rework.

## Cost

Hosted cost uses provider-reported spend. Legacy estimates are flagged
as `v0_cost_derived`. The run format also uses zero for missing spend.
For new rows the README labels a zero total as free only for an explicit
`:free` route. Unpriced and zero-spend runs are excluded from price picks.

Local cost is not measured yet: local runs record zero, and the board and README
show no price for them. The plan is `machine.$/h × wall-time ÷ items`, with owned
machines carrying an amortised rate (hardware ÷ expected life + power).
