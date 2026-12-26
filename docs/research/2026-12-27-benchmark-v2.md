# Benchmark v2 design evidence · 2026-12-27

Review of `7ed2c3c`. These are design choices informed by published evaluations.
All new prompts are original drafts. No source dataset, recording or test answer was imported.

## What the current results can tell us

- The [original topic definitions](https://github.com/umstek/zero-shot-ie-bench/blob/v0-final/bench.py#L80-L85) overlap. Policy on chips fits both politics and technology. The [mixed items](../../suites/decision/mixed-pool/items/en.jsonl) give bare labels without a tie-break. A vote by similar models cannot adjudicate intent. Moving mp-041 alone to technology gives Microsoft Decision 1.1, Gemini Decision 1 and Nemotron 3.5 perfect mixed scores. Moving mp-044 alone to business gives Mammoth a perfect score. This is sensitivity analysis on stored predictions, never a correction criterion.
- The hard sentiment block is mostly sarcastic criticism. Add neutral descriptions with emotionally charged words and a positive reversal. Keep sarcasm as a reported slice.
- [NER page](../../apps/board/src/routes/ner.tsx) plots `run.accuracy` as strict micro-F1. [Aggregation](../../packages/lake/src/aggregate.ts) computes whole-item accuracy. [The scorer](../../bench/src/tracks/ner/scorer.ts) already supports corpus span counts. Summary-only imports cannot recover them. Recompute from triples and show exact document match separately.
- [Suite hashing](../../bench/src/tracks/suite.ts) includes metadata and items, skipping the assets directory. Include content digests in item references and verify decoded media before sending. [System One](../../bench/src/providers/systemone.ts) groups by text. Equal prompts with different media must never share state.

## Evidence → test design

| Evidence | Consequence for zsib |
|---|---|
| [CheckList](https://aclanthology.org/2020.acl-main.442/) and [contrast sets](https://aclanthology.org/2020.findings-emnlp.117/) | Label each capability. Test invariance and answer flips separately. Score completeness of pairs, since one member can be guessed. |
| [Human label variation](https://aclanthology.org/2024.naacl-long.126/) and [adaptive holdout reuse](https://arxiv.org/abs/1506.02629) | Keep independent votes. Quarantine unresolved items. Publish retrospective results separately from a locked, unseen test. |
| [CleanCoNLL](https://aclanthology.org/2023.emnlp-main.533/) and [Universal NER](https://aclanthology.org/2024.naacl-long.243/) | Review all mentions and boundaries, including presumed negatives. Review each language under shared rules with local expertise. |
| [ZeroNER](https://aclanthology.org/2025.findings-acl.805/) | Treat label descriptions as an experimental variable. Bare types and definitions need different request identities. |
| [Balanced VQA](https://openaccess.thecvf.com/content_cvpr_2017/papers/Goyal_Making_the_v_CVPR_2017_paper.pdf) and [DocVQA](https://openaccess.thecvf.com/content/WACV2021/papers/Mathew_DocVQA_A_Dataset_for_VQA_on_Document_Images_WACV_2021_paper.pdf) | Reuse each prompt with opposing visual evidence. Split layout, reading, chart and spatial questions. |
| [MMAU](https://arxiv.org/abs/2410.19168) and [MSNER](https://aclanthology.org/2024.isa-1.2/) | Separate speech understanding from environmental sounds. A transcript diagnostic does not establish audio competence. Spoken entity tasks need explicit alignment rules. |
| [TempCompass](https://aclanthology.org/2024.findings-acl.517/) | Match scene content across clips while changing sequence or motion. Include a still-frame control to expose static shortcuts. |
| [HELM](https://arxiv.org/abs/2211.09110) and [paired inference in NLP](https://aclanthology.org/P18-1128/) | Report scenario, quality, calibration and cost together. Compare on matching items, resampling independent source groups. |

## Check on the wire before paying

- [OpenRouter Decisions](https://openrouter.ai/docs/guides/features/decisions-schema) allows media parts in state. Check endpoint support for `image_url`, `input_audio` and `video_url` separately. The legacy System One path needs its own check.
- [Workers AI Clef Omni](https://developers.cloudflare.com/workers-ai/models/clef-omni/) expects embedded audio and video and has duration and decoded-size limits. Budget video separately and strip sound on visual-only clips.
- [Clairic](https://developers.cloudflare.com/workers-ai/models/clairic/) can return a guess when the field value is null. Score `value`, preserve the guess for diagnosis, and test missing fields explicitly.

Recheck these contracts per route and revision at execution. Catalog claims alone establish no end-to-end support.

## Development pilot · 27 December

With the [draft key](../../suites/decision/mixed-v2/draft.yaml) fixed in advance,
send one bare choice at a time using the catalog adapters and `pilot` as the
question key. The following records exposure for review. No leaderboard runs.

| OpenRouter route and served revision | Observations |
|---|---|
| raven-1:free · 20261208 | Matched mx-101, 102, 107, 115, both members of ct-07 and ct-08 and local-si-0 through 2. For ct-04a/b it followed the quoted adjectives (positive, negative) instead of the proposed neutral reporting stance. |
| pplx-decider-v1.3:free · 20261112 | Matched the same mx subset, ct-07b and ct-08a. Chose sports for the club’s profit in ct-07a. HTTP 429 on ct-08b persisted on a delayed retry. Stopped before Sinhala and ct-04. |

Completed responses reported zero spend. No votes changed the key. Keep these
cases in public development data, outside a sealed confirmation set. No media
or NER inference was attempted. The NER inventory also found relation objects
in a ReLiK run, making non-null prediction counts an overestimate of usable spans.
