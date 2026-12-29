# Benchmark v2 · run plan

**Five suites signed.** `decision/mixed-v2`, `decision/hard-v2`,
`decision/contrast-v2`, `ner/spans-v2` and `typed-extract/fields-v2` are live. `decision/languages-v2` is live with answers checked by
two AI models, and by a person for five of its 35 questions. `decision/speech-languages-v2` is live with clips checked by a
speech-to-text model. Five more are
live with answers checked by one person: `decision/image-v2`, `decision/image-hard-v2`,
`decision/audio-v2`, `decision/video-v2` and `ner/records-v2`. The other questionnaires are drafts under `suites/<track>/<name>/draft.yaml`. They have no
`suite.yaml`, so the CLI cannot accidentally spend money on them.
The public pilot is development data. The v1 data stays intact. The NER board now ranks eligible span scores.

[Question decisions](07-questionnaires.md) · [Media production](08-media.md) ·
[Results and reuse](09-results.md) · [Research](../research/2026-12-27-benchmark-v2.md)

## Offline workflow

Run from the repo root. No provider key, runner or second laptop is needed.

```sh
bun install --frozen-lockfile
NODE_ENV=test bun test scripts/{plan,freeze,replay}-v2.test.ts
bun scripts/plan-v2.ts
review=_trials/v2-review
mkdir -p "$review"
bun scripts/plan-v2.ts --review --pool mixed > "$review/mixed-blind.jsonl"
bun scripts/plan-v2.ts --review --pool spans > "$review/spans-blind.jsonl"
bun scripts/replay-v2.ts > "$review/replay.jsonl"
```

Send reviewers only the blind files and a copy of the [blind rules](blind-rules.md).
Do not send repository links or the [question decisions](07-questionnaires.md),
which expose proposed answers. Omit `--pool` for all text tasks.

| Command | Output |
|---|---|
| `bun scripts/plan-v2.ts --inventory` | Candidate and missing v1 item IDs per deployment, with v1 NER metrics. No predictions or gold. |
| `bun scripts/replay-v2.ts --details` | Adds each item's stored prediction and target gold to the replay report. |

Keep `--key` and `--details` output private until voting closes.

After independent review, combine votes per pool in JSONL. Each line needs
`code`, a lowercase pseudonymous `reviewer` token, `answer` (exact option or
span triples), numeric `confidence` from 0 to 1, boolean `ambiguous` and a
`reason` string. Supply two votes per code. Any ambiguity, disagreement or
change to proposed gold requires a third reviewer with `"role":"adjudicator"`,
a resolved answer and written reason. Resolve balance failures before staging.

**What the live suites have.** The two independent votes are one person and one AI
model. The same person made every adjudication, after seeing the proposed answer, so
those rulings are not independent. "Signed" means this much and no more. See the
[audit](../research/2026-12-27-gold-audit.md).

```sh
bun scripts/freeze-v2.ts --pool mixed --votes "$review/mixed-votes.jsonl" --out "$review/mixed-stage"
bun scripts/replay-v2.ts --staged "$review/mixed-stage" --details > "$review/mixed-replay.jsonl"
```

Repeat with `spans`, `hard` or `contrast` in place of `mixed`. The last two have no v1
source, so replay does not apply to them, and each item stores its full prompt. Staging requires a new directory under
an existing parent. It writes a candidate suite, source map and private signoff.
Replay verifies the staged files against the votes and current draft. Without
`--staged`, it uses proposed gold for both cores. Add `--deployment <id>` to
inspect one deployment. Neither command promotes a suite or sends requests.

## Fill choice gaps

```sh
bun scripts/gap-v2.ts --provider openrouter --pools mixed,contrast --described --out _trials/cloud/openrouter.jsonl
```

The live suites use the described wording, and the importer refuses answers to the bare one.

This plans only. It lists each deployment with its missing question IDs, and a cost
estimate from past runs. Name only signed pools when sending. Unavailable deployments are left out of v2. Add `--send --max-usd N`
to dispatch. Answers go to the `--out` file, never to `runs/`. Rerun the same command
to resume. A charge the provider does not report counts against the cap at the held amount.
The cap stops new requests. It cannot stop one request from costing more than expected.
Combined with stored v1 answers, the result is a reused-plus-new cohort, not a fresh run.

## Import finished answers

```sh
bun scripts/import-v2.ts --suite decision/hard-v2 --hosted _trials/cloud/hard.jsonl
bun scripts/import-v2.ts --suite ner/spans-v2 --local <dir> --suffix @rep --machine colab-l4
```

This previews. Add `--write` to append the runs. Local answers must carry the hash of
the exact signed question. Existing runs are never touched. Runs written this way have
`source: import:v2`. The board shows them at `/results`, with cloud, GPU and laptop apart, and sums them up on its front page.

## Release checklist

| Step | Status and next check |
|---|---|
| 1. Lock questions | `decision/mixed-v2`, `ner/spans-v2`, `decision/hard-v2` and `decision/contrast-v2` are signed and live. `decision/languages-v2` is live on AI checks. The other drafts still need votes. |
| 2. Fix NER | The lake and board separate strict span F1, overlap F1 and document exact match. Summary imports remain visible. Verify the same metrics on signed v2 data before release. |
| 3. Replay | Offline rescoring, gap reports and new text request fingerprints are available. Implement immutable evaluation manifests and verified reuse before mixing in fresh answers. |
| 4. Fill text gaps | Start with free choice routes and a compatible GLiNER runner when available. Probe one positive and one empty NER document. Stop on wrong output shape. Then request only approved missing items. Run native-language and contrast diagnostics separately. |
| 5. Add new contracts | Implement typed field scoring, then image, speech, sound, silent video and audiovisual adapters in that order. Make each pass its own positive and counterfactual controls. Add protocol fixtures before enabling any route. |
| 6. Publish | Regenerate schemas and protocol bindings where affected. Run the [repository gates](../../AGENTS.md), check v1 tables unchanged, inspect staged v2 filters and compare export totals to manifests. Commit fresh runs with generated README tables. |

V2 is the front page of the board. V1 stays complete under `/v1`.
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
