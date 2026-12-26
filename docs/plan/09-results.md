# Results, history and incremental execution

## Keep three views

| View | Rows | Ranking rule |
|---|---|---|
| Historical | Frozen v1 runs and summary imports | Preserve recorded metrics, dates and provenance. |
| Retrospective | Re-score the fixed retained subset with a locked key | Compare identical item sets only. Report overlap and gaps. Never label this a full v2 run. |
| V2 | Complete manifest for a single task, modality, condition and language slice | Separate fresh, verified reuse plus fresh, and incomplete coverage. No combined multimodal or cross-track winner. |

### Current offline report

`bun scripts/replay-v2.ts` emits one JSONL row per compatible v1 source
deployment and core. It selects the latest scored run for the pinned hash.
The metric is null unless all retained items have usable predictions.
`--details` adds item lineage, answers and target gold. The report records
a draft digest and, after staging, a suite hash.

- `budget.gap_items` counts additions and unusable retained answers.
  Use this list to plan a **separate** follow-up on missing items.
- `budget.full_v2_inference_items` counts requests needed for a fresh complete
  cohort before retries. Historical candidates are unverified. The CLI has
  no automatic cache reads or gap dispatch yet.
- New successful items may record `observed_revision` and a
  `zsib-request-v1` fingerprint for text requests. It hashes the bench
  implementation, route, model, settings and ordered request, excluding
  gold. Unknown revisions, account-dependent routes and media can leave the
  fingerprint absent. A version-shaped string alone cannot prove an
  immutable release. Runner code and media bytes still need separate evidence.

### Reuse contract

1. Resolve the source suite by hash, then join by language and ID. Verify
   the original input and ordered question against the new row. Record a lineage
   mapping even for renamed items. A suite hash alone cannot identify an inference.
2. For new requests, hash canonical input bytes, media digests and order,
   language, rendered instructions, ordered labels and descriptions, field types,
   prompt wrapper, batching, preprocessing, thresholds, seed and all effective
   parameters. Include deployment, provider, endpoint, resolved model revision,
   adapter version, runner revision and runtime. Keep secrets out of the key.
   Exclude gold, difficulty, reviewer notes and scorer version. Pin those in the
   evaluation manifest instead.
3. Reuse only valid task-shaped predictions with exactly matched provenance.
   Missing request evidence, ambiguous version aliases and changed runtime settings
   restrict old rows to retrospective analysis. Inspect legacy adapter code before
   accepting any reconstructed fingerprint. Prefer a predeclared latest compatible
   source, never best score. Preserve failures in history. Missing, malformed,
   declined and errored predictions go to the gap list. An empty span array is valid
   only on a verified span contract. ReLiK relation outputs cannot substitute for NER.
4. Dispatch only approved gaps. If the served revision drifts, separate cohorts
   and re-plan. Keep the original source run and its cost, time and outputs intact.
   A changed label may be rescored. A rewritten sentence or reordered labels need
   fresh inference. A new calibration metric can use only the evidence actually stored.

### Artifact layout to implement

- Keep `runs/` append-only for actual requests. Record gap-batch membership,
  observed revision and per-item fingerprint in new records. Keep these batches
  out of the default latest-full-run selector.
- Store immutable evaluation manifests under a new data root
  `evaluations/<track>/<suite>/<evaluation-id>.json`. Include target suite hash,
  scorer revision, cohort, deployment, condition, language, item ID, source run
  ID, source language/ID, fingerprint, fresh/reused/missing state and reason.
  Enforce unique target keys, matching hashes, append-only CI and complete joins.
- Derive scores from referenced predictions and target gold in the lake. Emit
  summary JSON and item drill-down under `build/v2/`. Rebuilding from the same
  manifest must reproduce the same scores. Never copy past inference into a new run.

## Board and exports

Filter by suite/version → task → modality → condition → language → deployment.
Show NER as a first-class tab beside decisions, fields and media. Each row shows
revision, date range, requested, valid, reused, fresh, errors, missing and metric
denominators. Link to the item, source run, gold rationale and disagreement.
Download the same filtered rows as CSV and JSON. Generate separate README sections
only after the cohort is frozen. Keep v1 and diagnostic rows out of v2 picks.

| Task | Primary | Diagnostics |
|---|---|---|
| Choice | Exact accuracy overall and per task | Macro-F1, confusion matrix, per-language accuracy and equal-language mean. Separate native and translated data. |
| NER | Strict corpus micro-F1 = 2TP / (2TP + FP + FN) over labeled spans | Strict P/R, per-type F1 and support, greedy overlap F1, document exact match, boundary vs type errors, false positives on empty documents. |
| Typed extraction | Exact field accuracy | All-fields exact, present vs absent scores, null detection, evidence offsets where supplied. |
| Media | Accuracy within modality | All-correct groups, control gaps and failures by codec or duration. |

Deduplicate identical spans. A zero corpus denominator is unscored. A completed
empty document can earn exact match. Distinguish accuracy over valid responses
from end-to-end success over attempted questions including errors. Incomplete or
failed cohorts have no headline rank. Preserve full-vector Brier and picked-label
ECE with coverage and probability source. Reranker confidence stays separate.

Show measured USD per thousand successful items, raw spend including billed
failures, p50/p95 latency and failure rate by cohort. Separate historical cost
from incremental spend. Never count cache hits as instant calls or missing prices
as free. Show media duration and cost per minute for audio and video.

For comparisons use paired differences on common valid items, a shared coverage
table and 95% paired bootstrap intervals by source group. Resample translations,
contrasts and audiovisual variants together. Recompute corpus metrics per sample.
Suppress inferential claims on tiny slices. Show ties and uncertainty before price.
