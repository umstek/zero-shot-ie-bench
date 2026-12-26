# Benchmark v2 · run plan

**Design PR.** Start offline. Draft questionnaires are under `suites/<track>/<name>/draft.yaml`.
They have no `suite.yaml`, so the CLI cannot accidentally spend money on them.
The public pilot is development data. No v1 answers, suites or standings change.

[Question decisions](07-questionnaires.md) · [Media production](08-media.md) ·
[Results and reuse](09-results.md) · [Research](../research/2026-12-27-benchmark-v2.md)

## Next session

Run from the repo root with Bun. No key, runner or second laptop is needed.

```sh
bun install --frozen-lockfile
NODE_ENV=test bun test scripts/plan-v2.test.ts
bun scripts/plan-v2.ts
mkdir -p _trials/v2-review
bun scripts/plan-v2.ts --review > _trials/v2-review/blind.jsonl
bun scripts/plan-v2.ts --key > _trials/v2-review/key.jsonl
bun scripts/plan-v2.ts --inventory > _trials/v2-review/history.jsonl
```

Share only the blind file and labeling rules with reviewers. Keep the key separate.
The inventory screens the latest scored v1 source per deployment for stored answers on
**kept** items. It also recomputes v1 NER metrics where possible. It cannot authorize
a cache hit, price a future call or run v2. The summary lists media briefs separately.

## Build and release in order

| Step | Work and exit test |
|---|---|
| 1. Lock questions | Resolve independent reviews, rights and language checks. Export approved rows as new immutable suite IDs, e.g. `decision/mixed-v2` and `ner/spans-v2`. Set metadata version 2. Pin hashes, include a source map and update suite discovery tests. Verify round-trip text, ordered options and spans against the signed-off key. |
| 2. Fix NER first | Wire corpus counts from the existing span scorer into lake and board. Test document exact vs micro-F1, unknown labels, non-BMP offsets, empty answers and relation payload rejection. Keep summary-only imports in history. |
| 3. Implement offline replay | Add request fingerprints, source references, coverage and missing-item export to schema, CLI and lake. Run twice with network disabled. Same report, zero dispatches, no source writes. Test that changing only gold hits and changing options, adapter, thresholds or bytes misses. |
| 4. Fill text gaps | Start with free choice routes and a compatible GLiNER runner when available. Probe one positive and one empty NER document. Stop on wrong output shape. Then request only approved missing items. Run native-language and contrast diagnostics separately. |
| 5. Add new contracts | Implement typed field scoring, then image, speech, sound, silent video and audiovisual adapters in that order. Make each pass its own positive and counterfactual controls. Add protocol fixtures before enabling any route. |
| 6. Publish | Regenerate schemas and protocol bindings where affected. Run the [repository gates](../../AGENTS.md), check v1 tables unchanged, inspect staged v2 filters and compare export totals to manifests. Commit fresh runs with generated README tables. |

Steps 1–6 describe future work. Keep v1 as default until the first comparable v2 cohort passes.
Use a separate fixed canary per task for drift checks. Do not substitute it for the full pool.

## Spend and availability

- Default to offline and a zero paid budget. The future dry run must list exact missing IDs,
  eligible hosts, counts by modality, estimated cost range and unknowns. Require an explicit
  deployment allowlist, max calls, USD cap and media duration cap before dispatch.
- Reserve a conservative request ceiling including retries before sending. Block paid work
  with unknown upper bounds. Account for per-request fees, output limits, repeated fields,
  images and duration. Keep estimates separate from actual spend.
- Checkpoint each completed request outside the lake. Resume by fingerprint. Honor retry-after,
  cap attempts, stop on auth, unexpected charges, revision changes or repeated gateway failures.
  Never substitute paid routes for free ones. Finalize immutable partial runs on interruption.
- Queue unavailable machines and credentials separately. Retired routes remain historical.
  A missing laptop cannot block the offline review or other hosts.

## Beyond the public pilot

Build an independently authored, sealed confirmation set after piloting. Use unseen
source groups and fresh media, split before translation or augmentation. Keep test keys
private until evaluation. Expand in balanced batches by capability. Size from pilot
discordance and the smallest meaningful paired difference, targeting 80% power at 5%
significance. Freeze size and analysis before opening results. If costs prevent that,
publish descriptive findings only. No claims of a definitive winner from a small pilot.
