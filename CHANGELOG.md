# Changelog

One entry per release or arrival round. The run history itself lives in
`runs/` (append-only); every table below is generated from the lake by
`bun run render` — nothing here is a hand-edited number.

## v2.0.2 (2026-12-29)

- Updated every dependency that cannot change a model's answers, and closed
  the security alerts that allows. Model libraries stay on their validated
  versions.

## v2.0.1 (2026-12-29)

- CI runs once, on `main` before staging, and no longer on pull requests.
- Replaced Renovate with Dependabot security updates.

## v2.0.0 (2026-12-29)

- Added eight local models: GLiClass v4 Edge, Vela 3.1 Pico 150M, Vela 3
  Fast, Classify 500M, Indic GLiNER Base, Otter Cross, mGLiNERx and
  GLiNER-MoE Multilingual, whose card lists Sinhala. The last has its own
  [runner](runners/gliner-moe/README.md).
- Retired Von, which its author has archived.
- Added benchmark v2 results on a new board page. Every model gets the same
  texts and labels. Cloud, GPU and laptop results have separate tables.
- Added accuracy against speed charts to the v2 page, one per place the models ran, and
  accuracy against price for the cloud.
- Benchmark v2 is now the front page. Version 1 moved to `/v1`, and its old
  addresses redirect. Models, terms and methods moved to `/about`.
- Added cloud name-finding through OpenRouter's extraction models.
- Ran the eight Fastino models on the v2 questions.
- Tested [several questions in one request](docs/research/2026-12-27-batching.md)
  on the cloud decision models.
- Added `decision/image-v2`, `decision/audio-v2` and `decision/video-v2`, and ran them on
  the cloud models that take each kind of file.
- Added `decision/image-hard-v2`, a harder set of pictures.
- The small-decisions runner takes pictures (D1, Decision 3.0, Intern-Decision), sound
  (D1 Omni) and video (Decision 3.0).
- Added `ner/records-v2`: tracking codes, cities, carriers, dates, times and rooms.
- Fixed name positions when a cloud model returns names without them: a name now takes a
  place that no other label holds. Affected models were tested again.
- The bench stops when an adapter would drop a picture, sound or video, sends no question
  IDs to cloud models, and never gives credit for a missing answer.
- Added `decision/languages-v2`. The board shows its 17 questions on understanding a short text
  in nine languages. Its 18 on naming the language of a text are stored but not shown: naming a
  language is tested on speech.
- Added a [questions page](https://zsib.umstek.com/questions): read, hear or watch every shown
  v2 question, answer it, see your place among the models, and challenge an answer.
- Fixed the React error that every prerendered board page logged while loading.
- Added [what the benchmark covers](docs/coverage.md), made from the data.
- Added `decision/speech-languages-v2`: one spoken clip in each of nine languages, asked which
  language it is and what it says.
- Asked the cloud decision models every v2 choice question again. The first requests carried
  question numbers, and in parts of two sets those numbers follow the order of the right answers.
- Runners report the device each request used, and no device when that is unclear.
- Ran every model on every v2 question set it can take. The large Ollaya, Decision and
  Decision 3.0 models now have laptop results next to their GPU results.
- The bench tries again after a gateway timeout, and times only the try that answered. SubQ Snap
  and ScaleDown Classify-1 now have complete runs.
- A new front page shows who is best at each job and by how much, helps to find a model, and says
  if self-hosting is good enough. The full results moved to `/results`, one job at a time.
- Result tables can be sorted, searched and filtered. Hard words have an explanation.
- Finding names has speed and price charts.
- Field models that return text only are asked for text, and their dates and numbers are read back.
- Signed `decision/hard-v2`: sarcasm, misleading topics and short policies,
  with every rule stated in the prompt.
- Signed `decision/contrast-v2`: pairs of texts that differ by a few words,
  scored only when both answers are right. Pair ct-04 is not scored: its
  answer needs a rule that was missing from the prompt.
- Signed `typed-extract/fields-v2` and scored typed extraction for the first
  time: invoice number, due date and total, with some left out on purpose.
- The [small-decisions runner](runners/small-decisions/README.md) now serves
  JevK5-Lite and the local BGE, GTE, mxbai and Nemotron rerankers.

- Enabled local GLiNER2.5 classification and span extraction in the
  [GLiNER runner](runners/gliner/README.md), including the Decide checkpoint.

- Corrected the NER chart to rank strict corpus span F1. The board now
  shows overlap F1 and document exact match separately.
- Added [v2 questionnaires and offline tools](docs/plan/06-benchmark-v2.md)
  for blind review, staged gold labels, historical rescoring and gap reports.
  The bench records revision and request evidence for future reuse.

- Added hosted decisions from Subquadratic, Modaic, Vercel AI Gateway,
  Model Studio, Foundry, DigitalOcean, Upstage, meraGPT, Bespoke, Hanzo,
  Djev, OpenAI and Snowflake. Added direct Jev 1.16 and OpenRouter
  Decisions v1 deployments. See the [provider guide](docs/hosted-providers.md).
- Added Fastino GLiNER2 variants, Knowledgator NER, Hugging Face
  classification and native reranking via Cohere, Voyage AI, Mixedbread,
  Jina AI and Workers AI.
- Added typed extraction adapters for OpenRouter and Workers AI. The
  playground can try OpenRouter fields with a personal key. The board
  shows deployment status, provider documentation and playground links.
- Disabled Fastino storage in requests, corrected TypeLLM thinking
  requests and distinguished unknown retention and unreported spend.
  Kept historical scores for delisted routes and scheduled the
  Perplexity Decider Flash v1.2 sunset.
- Benchmarked OpenRouter Snap 1.3, Jev 1.13 and 1.14, Parallel Decisions
  Fast, raven-1 and ScaleDown Classify-1. ScaleDown encountered upstream
  timeouts. See the generated README tables and board run history.
- Model pages start with a short summary of their version 2 results, made from the data,
  and link to similar models.
- Pages have clear titles, link previews, structured data and dates in the sitemap. Wrong
  addresses now give a real 404 page, and models without a result stay out of search engines.
- The chart library loads only on pages with charts.

## v1.3.0 (2026-12-21)

- **December 2026 cloud-only catalog additions & OpenRouter benchmark round:** added new OpenRouter & Workers AI decision/typed-extraction models (Clef 2, Clairic, Gemini Decision 2, Bison 1, Groundhog 1, Drex Max v2, Nemotron 3.5 Decision 8B, Liquid D1.2/D1.3, Guardian 1 Decider, HeyGen Decision 1/Turbo, Celeris 1.1 Decision, Sage2, Classify-1, LingDT Decision Fast 1.0, raven-1, Prism, Decisions Fast), new OpenRouter rerankers (Amazon Rerank 1.0, Cohere Rerank 5 Fast/Pro, VoyageAI by MongoDB Rerank 3/3-lite, Nemotron 3.5 Rerank 8B, Qwen3 Reranker 0.6B), and OpenRouter deployments for Clef/Clef-flash/Clef-omni, Jev 1.16, and Span-01 Lite free. Benched the newly added OpenRouter decision and rerank deployments on `decision/mixed-pool` and `decision/multilingual-pool` (Clairic is `typed-extract`, Morph Prism only accepts AI-detection options, LangChain raven-1 returned global HTTP 429, and Parallel Decisions Fast / ScaleDown Classify-1 reject `null` System One option descriptions). Scores, calibration, latencies, and costs are in the generated README tables and on each model's board page.
- **Workspace maintenance:** upgraded workspace JS/TS dependencies and bumped the Python runner pytest floor.

## v1.2.0 (2026-12-10)

- **2026-12-07 — Colab L4 GPU self-hosted benchmark round** ([PR #72](https://github.com/umstek/zero-shot-ie-bench/pull/72)): benched previously unbenchmarked local deployments (`decider-2b.local`, `laya-multilingual.local`, `gliner-relex-multi-v1.0.local`, `relik-relation-extraction-small.local`) and added + benched larger GPU-only open-weight siblings on Google Colab NVIDIA L4 (`colab-l4`, `gpu-l4-s-ass1b0-v5tpojmu9esj`, `2.73 CU/hr`): `vllm-sr/d3-mini`, `vllm-sr/d3-flash`, `vllm-sr/decision-2.0-nox`, `vllm-sr/decision-2.0-lux`, and `frontiersmind/lumma-fev-9b`. Added CUDA device env-var support to `small-decisions` and `gliner`, added the `lumma` module to `small-decisions`, and added `ZSIB_MACHINE` / `ZSIB_GIT_SHA` overrides to `bench`. Scores and latencies are in the generated README tables and on each model's board page.

## v1.1.2 (2026-12-06)

- Added a GitHub repository icon link to the board navigation bar and matching icons to all overview action buttons ([PR #68](https://github.com/umstek/zero-shot-ie-bench/pull/68)).

## v1.1.1 (2026-12-05)

- Migrated Cloudflare staging and production deployments to Alchemy ([PR #66](https://github.com/umstek/zero-shot-ie-bench/pull/66)).

## v1.1.0 (2026-12-05)

- Removed the `decision/gate-12` trial gate suite; new models are now benched straight on the full pools (the 12 questions remain in `decision/mixed-pool`).
- `decision/canary` is now version 2 — a notes-only edit that drops the gate reference; its items are unchanged, and both canary suite hashes are pinned in the tests.
- **2026-12-03 — new-system arrival round**: +9 hosted deployments on the
  existing `openrouter.systemone` adapter, benched the same day straight on
  the full pools — Gemini Decision 1 (first Google family in the catalog),
  Microsoft Decision-1.1, Liquid D1.2-ultra and D1.3-ultra, Base Labs'
  Mammoth 1 27B and Joey 1 2B, Drex Max, Perplexity's Decider V1.3 and
  Decider Flash V1.3. The two Deciders ride `:free` slugs (their plain slugs
  redirect there) and saw no rate-limit pauses. Rebenched on 2026-12-04 after
  the adapter fix below, so each model's latest run carries probabilities.
  Scores, latency and cost are in the generated README tables and on each
  model's board page, not repeated here.
- Open weights settled four licenses and sizes: Mammoth 1 / Joey 1 are
  MIT + Apache-2.0 on HF, Decider V1.3 / Flash V1.3 are Apache-2.0 (both
  ungated), and Drex Max's are Open RAIL-M (`nace-ai/drex-max-v1`).
  Gemini Decision 1 is the round's only †: its listing's data policy
  retains prompts for 55 days. Every other new endpoint lists
  `retainsPrompts: false`.
- **The System One adapter keeps probabilities.** OpenRouter answers a
  choice with `{choice: "label", probabilities: {label: p, …}, confidence:
  p}`; the adapter only read an option-aligned list, so every hosted run to
  date — v0's included — stored `prob: null` and could feed neither ECE nor
  Brier. A choice answer now records the picked label's own probability in
  `prob` and the label-keyed distribution in a new `probs` field on the run
  item; a label map is kept only when its labels are exactly the requested
  options, its values lie in [0, 1] and its mass is within 0.01 of 1, the
  picked label's probability is recorded only when the pick is one of those
  options, and OpenRouter's separate `confidence` is never used as the
  picked label's probability. Every choice item also stores the labels it
  was asked for, in `choice_options`, so a later suite version cannot change
  how a stored distribution is scored. Hosted runs outside this round keep
  `prob: null` until rebenched.
- **Calibration is published.** The lake now computes Brier and ECE per run
  from the stored probabilities — `brier` and `ece` on every run in
  `build/*.runs.json`, `null` when a run has none — published in a generated
  calibration table in the README and on the board's model pages.
- **Hosted runs record their resolved `endpoint` and `adapter`** in
  `where`: `bench.git_sha` is HEAD at run time, which need not hold the
  catalog entry yet.
- **Elephant-1's free endpoint was withdrawn.** OpenRouter's
  `baseten/elephant-1:free` answers 404 (observed 2026-12-04) and names the
  paid `baseten/elephant-1` as its replacement. The catalog gains that paid
  deployment, benched on both pools; the free one keeps its earlier runs as
  history and cannot be rebenched.
- **Three licenses corrected from Hugging Face.** Decider V1.2 and Decider
  Flash V1.2 have ungated Apache-2.0 weights (`perplexity-ai/pplx-decider-v1.2`
  and `…-flash-v1.2`), so both are open-weights models, not proprietary;
  span-02's license is Apache-2.0, not proprietary — its notes already said
  the weights were open.
- **Runs record when they started.** `started_at` is now the moment a run
  begins — the bench creates its writer just before the first item — and
  `finished_at` the moment it is written, so the interval is the run's
  duration. Runs this bench wrote before the change carry the write time in
  both fields; those records stay as written.

## v1.0.2 (2026-11-26)

- Wired [edge-comments](https://github.com/umstek/edge-comments) as a per-page feedback & discussion section across `apps/board` (Turnstile-protected posting, 1-level replies, pagination, and cookie-based self-delete; [PR #58](https://github.com/umstek/zero-shot-ie-bench/pull/58)).

## v1.0.1 (2026-11-25)

- Overview page (`apps/board`) and `README.md` now explain the model types covered (decision models, zero-shot classifiers, rerankers, NER & relation extractors), input modalities (text benchmarked; image/audio/video vendor-claimed), and a benchmark glossary ([PR #57](https://github.com/umstek/zero-shot-ie-bench/pull/57)).
- Added `AGENTS.md` checklist for adding or updating models, versions, and tracks.

## v1.0.0 (2026-11-24)

- First `v1.0.0` release after the TypeScript + Bun monorepo restructure (`packages/schema`, `packages/lake`, `bench`, `runners/*`, `apps/board`, `apps/cloud`, `apps/local`).
- Unified static Cloudflare deployment at [zsib.umstek.com](https://zsib.umstek.com) (board with a new Overview introduction landing page at `/` plus `/picks`, `/explore`, `/compare`, `/ner`, `/model/*`, and browser BYOK tryer at `/try/`) with 301 redirect aliases and `noindex` staging at [zsib.staging.umstek.com](https://zsib.staging.umstek.com).
- Migrated hosting to Cloudflare's `cf` CLI (`cloudflare.config.ts`) and GitHub Actions (`main` → staging, published GitHub Releases → production).

## 2026-11-12 — board polish round

- **`apps/board` prerenders every route at build time** — 85 pages (picks,
  explorer, charts, NER, 81 model pages) with per-route `<title>`/description
  shared between the prerenderer and SPA navigation, and the browser entry now
  hydrates instead of re-rendering, so crawlers see real content and the page
  doesn't blank on load. A data-as-of stamp in the footer shows the newest run
  date.
- Charts page gained three cards over the same canonical latest-scored
  mixed-pool runs as the explorer: a **cost-vs-speed** scatter with its own
  Pareto frontier, **ranked top-20** accuracy/latency bars, and an
  **item-difficulty** spectrum fed by a new `build/spectrum.json` (per-question
  accuracy across systems; adapter failures are not attempts).
- The lake records **measured browser-CORS verdicts per provider** (dated,
  credential-free OPTIONS preflights against the real POST paths; only
  OpenRouter currently passes) and `apps/cloud` badges its picker accordingly.
- **Capability matrix ported from v0** into 49 model catalogs as an optional
  11-key schema block; families the v0 app never charted stay unset.
- The NER trio (GLiNER-relex, ReLiK, GLiREL) was attempted on
  `ner/graded-pool` and **deferred** — the runner islands' Python environments
  are gone from this machine; the append-only deferred rows record why.
- CI builds the board bundle + prerender as a gate; determinism remains
  unbuilt (needs a new flat suite first).

## 2026-11-11 — app split

- `apps/playground` split into two apps and deleted. **`apps/local`** keeps the
  live-local-runner half (`/api/runners`, `/api/runner-ask`) and holds no
  credentials of any kind. **`apps/cloud`** is the new hosted half: a static
  Vite + React page where the bench adapters run in the browser with the user's
  own keys — React state only, nothing stored or logged; a network failure
  surfaces a CORS hint. The lake now emits `adapter`/`endpoint`/`api_slug` on
  hosted deployment rows plus `build/providers.json` (base_url + env var
  names, never values) to feed it.

## 2026-11-11 — new-system arrival round

- **Hosted catalog** (+5 deployments, benched same day): Morph Reflex,
  Liquid D1.1, Drex v2.0, Drex Max Finance, Span-02 — all on the existing
  `openrouter.systemone` adapter. A sixth arrival, TypeSafe's Jev Router,
  was pulled back: the OpenRouter web listing resolves but the API route
  400s (stub) — tracked in docs/pending-access.md.
- **Gate override #2** (recorded, per the adding-a-model recipe): the
  gate-12 screening was skipped for this round at the user's call —
  arrivals went straight to mixed-pool + multilingual-pool. Results —
  mixed: reflex 45/48, d1.1 44/48, drex-v2.0 / drex-max-finance / span-02
  43/48; multilingual: reflex / d1.1 / drex-max-finance 54/54, drex-v2.0 /
  span-02 53/54; 0 errors anywhere, p50 604–856 ms. span-02's open weights
  (ungated, 15.8B) settled its params_b.
- **Local islands** (+3 servable): laya-multilingual (gliner island, one
  registry row — laya==0.4.14 loads it generically), decider-2b
  (systemone-local; decider.py refactored to per-checkpoint machinery),
  decima:agent (small-decisions Ollaya table; needs the 0.13.0+ daemon to
  run). GLiDE-0.4B enters the catalog with its island module deferred (its
  Python API ships inside the HF repo, not on PyPI — see
  docs/pending-access.md).
- **docs/pending-access.md**: the keys/access list (10 vendors + the
  Jev Router stub) plus engineering deferrals and next-round CPU-small
  candidates from the 2026-11-11 research fan-out. HF gating check across
  all 36 researched repos: only MoLeMo-Lab/mojev is gated (auto) — and it
  is already benched via a pinned commit; nothing this round needs an
  unlock.

## 2026-10-24 — restructure (phases 0–4)

- **Phase 0**: v0 frozen at tag `v0-final`; the flat repo moved under
  `legacy/` (deleted at the end of this restructure).
- **Phase 1**: Bun + TypeScript 7 monorepo spine; `packages/schema` (Zod 4)
  generating `catalog/schema/`; the whole v0 system catalog extracted —
  81 systems / 78 benched / 38 families, matching the v0-final README
  headline exactly; providers, tracks, languages, `machines/seoul.yaml`.
- **Phase 2**: suites (mixed-pool 48, gate-12, multilingual 6×9 parallel,
  canaries, NER 18) with deterministic hashes; 171 `legacy-v0` runs
  imported from the v0 results; `packages/lake` (plain TS) + `bench render`
  regenerating the README tables — cell-for-cell identical to v0-final
  (193 rows). v0 editorial quirks are carried as documented bookkeeping
  (arrival-order ranks, verbatim latency cells, half-even percentages,
  per-endpoint † flags, one table-vs-data drift).
- **Phase 3**: `runners/_protocol` + six islands (gliner,
  systemone-local, von, relik, small-decisions, nanodiff), one
  independent uv project each, Pyrefly clean, weight-gated tests; real
  weights exercised on von, relik and small-decisions' engines.
- **Phase 4**: the TS bench — six provider adapters, decision/NER scorers,
  `run`/`canary`/`doctor` CLI, deferred-run feasibility path, bench-owned
  retries. **First rebench history**: 10 of 11 acceptance targets re-ran
  the mixed pool within noise of v0 (elephant-1 exactly 89.6% through its
  free-tier pacing); clef 401 — no `CLOUDFLARE_AUTH_TOKEN` on the account
  (v0 rode a cf CLI session), a truthful item-error state awaiting a
  token. First drift data points recorded: d1-ultra −4.2pp, glide −8.3pp,
  typellm −8.3pp, solar-decide +2.1pp, gpt-6-luna +2.1pp.

## v0 history (2026-09-20 → 2026-10-24)

The narrative record of the v0 era — arrival rounds, trial gates, culled
systems — is preserved verbatim at tag `v0-final` (README + TRIALS.md).
Highlights: 81 systems across 38 families benched from 2026-09-20
(7-system first run) through 2026-10-24 (Elephant-1, GPT-6 Luna
Decisions); the 12-question trial gate with one recorded override
(jev-1.14.0, 2026-10-17); the multilingual pool at 54 texts × 9
languages with popular/medium/rare tiers; the elephant-1 free-tier and
luna ZDR-toggle notes. Every number is citable at the tag.
