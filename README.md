# zero-shot-ie-bench

Zero-shot information-extraction and classification benchmark: a curated
catalog of decision, classification, NER and reranking systems — hosted
APIs and local runner islands — benched against versioned, multilingual
suites, with an append-only run history and generated result tables.

**Live:** [zsib.umstek.com](https://zsib.umstek.com) (benchmark board) · [zsib.umstek.com/try/](https://zsib.umstek.com/try/) (browser BYOK tryer)

- **Catalog** (`catalog/`): one YAML per system; providers, tracks,
  languages, machines. Schema-validated (`bun run validate`).
- **Suites** (`suites/`): versioned parallel-item pools with content
  hashes. Canary suites are the cheap scheduled nerf-detector.
- **Runs** (`runs/`): append-only; every table below is generated from
  them (`bun run lake && bun run render`). Rebenching adds history; a
  nerf or improvement shows up as drift.
- **Bench** (`bench/`): TypeScript + Bun — provider adapters (one per
  API contract), scorers per track, `run | canary | doctor`.
- **Runners** (`runners/`): one independent Python/uv project per
  dependency island, all speaking one HTTP protocol; a machine that
  benches needs Bun next to uv, nothing else.
- **Board / Playground** (`apps/`): static decision board and a
  try-it UI for hosted + live-local models.

See the [hosted provider guide](docs/hosted-providers.md) for credentials,
browser support and examples. The [provider audit](docs/research/2026-12-26-hosted-provider-audit.md)
records how route availability was checked.

Quickstart: `bun install` · `bun run check` (typecheck + tests + lint) ·
`bun run render` (lake + README tables) · `bun run --cwd bench dev
doctor`. Deeper docs: [methodology](docs/methodology.md) (scoring,
deferred runs, cost model) · [adding a model](docs/adding-a-model.md)
(the 3-step recipe) · [the restructure plan](docs/plan/00-index.md) · [hosting](docs/hosting.md).

The v0 era (2026-09-20 → 2026-10-24, 81 systems / 38 families) is
preserved verbatim at tag `v0-final`; history since lives in
[CHANGELOG.md](CHANGELOG.md) and the run records themselves.

## What's covered

All systems are **zero-shot**: the task (labels, label descriptions,
or an entity schema) is given at inference time, with no task-specific
training. A model can belong to more than one group.

| Group | What it does | How it's benched | Families |
|---|---|---|---|
| **Decision models** (`decision`, `score`) | LMs trained to answer one structured question (pick an option, yes/no, or score on a rubric) and return a probability for every allowed answer instead of free text | Choice questions (mixed pool, multilingual pool); accuracy + Brier/ECE calibration | Jev, SubQ Snap, Mo, Bailian, Nimble, meraGPT Decider, Kai, Djev, Snowflake Decision, Decider, D1, Solar Decide, Laya, Lumma, Decision 2.0 / D3, Vela, GLiClass v4, TypeLLM, Clef, Gemini Decision, Mammoth, Joey, Bison, Groundhog, Nemotron Decision, HeyGen Decision, Sage, Celeris, ScaleDown, LingDT, raven-1, Parallel… |
| **Zero-shot classifiers** (`classify`) | Small encoders that score text against each candidate label (NLI entailment or GLiClass-style one-pass) | Same choice questions; the top label is the answer | BART MNLI, NLI DeBERTa-v3 / ModernBERT, Classify 500M, GLiClass, GLiNER2, GLiNER2.5, GLiFormer |
| **Rerankers** (`rerank`) | Search cross-encoders that score how relevant each document is to a query (the second stage in retrieval/RAG) | Used as classifiers: query = the text, documents = labels with their descriptions; argmax + softmax | Jina Reranker, Cohere Rerank, Voyage Rerank, BGE reranker, mxbai-rerank, GTE reranker, Amazon Rerank, Nemotron Rerank, Qwen3 Reranker |
| **NER & relation extractors** (`ner`, `relation`) | Named-entity recognition: find and label exact text spans for any entity types named at run time; relations link entity pairs | Graded NER pool; strict + partial span micro-F1 | Extract-it, GLiNER2, GLiNER2.5, GLiNER-relex, Indic GLiNER, GLiNER-MoE, mGLiNERx, Otter, Vela, GLiFormer, GLiREL, ReLiK |
| **Typed extraction** (`typed-extract`) | Read named fields and return values with evidence where available | Try text, number and date fields in the [playground](https://zsib.umstek.com/try/). Scored on a small set of short invoices; see the [board](https://zsib.umstek.com/). | Clairic, Clairic Flash, Schematron, ScaleDown Extract |

**Modalities.** Every catalog model reads text, and most suites are text. Some
models also claim image, audio or video input, recorded as vendor claims in
`catalog/` (counts on the
[board](https://zsib.umstek.com/about#what-we-cover)). Four small suites,
`decision/image-v2`, `decision/image-hard-v2`, `decision/audio-v2` and
`decision/video-v2`, test those claims. Their files were made for this benchmark by code or AI models.

**The questions.** Read, answer and challenge them on the
[questions page](https://zsib.umstek.com/questions).

**All dimensions.** [What the benchmark covers](docs/coverage.md) lists the models and question
sets by input, job, place and language, and what is still missing.

**Languages.** Most v2 questions are in English. `decision/languages-v2` asks English questions
about texts in nine other languages, and `decision/speech-languages-v2` asks which
of those languages a clip is in and what it says.

Contributors and coding agents: see [AGENTS.md](AGENTS.md) for which files to
touch when adding or updating a model.

Planned tracks with schemas but no suites yet: `schema-extract` and
`event` (see [`catalog/tracks.yaml`](catalog/tracks.yaml)).

## Mixed-pool spectrum benchmark

Every system answers the same 48 mixed classification questions
(sentiment + topic, measured difficulty); extractors also answer 18 NER
questions. A † marks hosted rows without an assured zero-retention route.
Partial rows show the fraction of requests with errors. Failed requests
count as incorrect, and calibration uses only reported probabilities.
Historical results include unavailable routes. Check the [Explorer](https://zsib.umstek.com/v1/explore)
for current status and confirm retention settings before submitting data.

<!-- gen:mixed-pool -->
| System | Classification | s/question | NER exact | s/question |
|---|---|---|---|---|
| Nemotron 3.5 Decision 8B (OpenRouter) | **97.9%** | 0.328 | n/a |  |
| Gemini Decision 1 (OpenRouter) † | **97.9%** | 0.53 | n/a |  |
| Microsoft Decision-1.1 (OpenRouter) | **97.9%** | 0.598 | n/a |  |
| Mammoth 1 27B (OpenRouter) | **97.9%** | 0.599 | n/a |  |
| Jev 1.14 (OpenRouter) † | 95.8% | 0.259 | n/a |  |
| Jev 1.13 (OpenRouter) † | 95.8% | 0.265 | n/a |  |
| Decider V1.3 27B (OpenRouter) | 95.8% | 0.36 | n/a |  |
| Gemini Decision 2 (OpenRouter) † | 95.8% | 0.552 | n/a |  |
| D1 (OpenRouter) † | 93.8% | 0.031 | n/a |  |
| Solar Decide Flash (OpenRouter) † | 93.8% | 0.069 | n/a |  |
| Decider V1 27B (OpenRouter) | 93.8% | 0.075 | n/a |  |
| Decider V1.1 27B (OpenRouter) | 93.8% | 0.080 | n/a |  |
| GPT-6 Luna Decisions (OpenRouter) † | 93.8% | 0.243 | n/a |  |
| Reflex (OpenRouter) † | 93.8% | 0.604 | n/a |  |
| Drex Max (OpenRouter) | 93.8% | 0.613 | n/a |  |
| Microsoft Decision-1 (OpenRouter) | 91.7% | 0.065 | n/a |  |
| TypeLLM thinking (hosted) † | 91.7% | 0.338 | n/a |  |
| Decision 3.0 Nano 2B (local) | 91.7% | 9.376 | n/a |  |
| Decision 2.0 Lux 9B (local) | 91.7% | 0.087 | n/a |  |
| Jev 1.16 (OpenRouter) † | 91.7% | 0.302 | n/a |  |
| Decider V1.2 27B (OpenRouter) | 91.7% | 0.327 | n/a |  |
| Guardian 1 Decider (OpenRouter) | 91.7% | 0.34 | n/a |  |
| Groundhog 1 26B-A4B (OpenRouter) | 91.7% | 0.406 | n/a |  |
| Bison 1 31B (OpenRouter) | 91.7% | 0.41 | n/a |  |
| SubQ Snap 1.3 (OpenRouter) † | 91.7% | 0.41 | n/a |  |
| Solar Decide (OpenRouter) † | 91.7% | 0.412 | n/a |  |
| D1-ultra (OpenRouter) † | 91.7% | 0.415 | n/a |  |
| Drex Max v2 (OpenRouter) | 91.7% | 0.447 | n/a |  |
| Drex v1.5 (OpenRouter) | 91.7% | 0.537 | n/a |  |
| D1.2-ultra (OpenRouter) | 91.7% | 0.595 | n/a |  |
| raven-1 (OpenRouter) † | 91.7% | 0.649 | n/a |  |
| D1.3-ultra (OpenRouter) | 91.7% | 0.688 | n/a |  |
| D1.1 (OpenRouter) † | 91.7% | 0.708 | n/a |  |
| Classify-1 (OpenRouter) (partial, 2/48 errors) | 91.7% | 17.462 | n/a |  |
| Mercury Decide (OpenRouter) † | 89.6% | 0.051 | n/a |  |
| Clef-omni (Workers AI) | 89.6% | 0.040 | n/a |  |
| arbiter 4B (Ollaya) | 89.6% | 4.878 | n/a |  |
| Jev (cloud, jev-1.14.0) | 89.6% | 0.246 | n/a |  |
| Clef-omni (OpenRouter) | 89.6% | 0.251 | n/a |  |
| Decider Flash V1.3 (OpenRouter) | 89.6% | 0.278 | n/a |  |
| Celeris 1.1 Decision (OpenRouter) † | 89.6% | 0.283 | n/a |  |
| D1.3 (OpenRouter) | 89.6% | 0.428 | n/a |  |
| HeyGen Decision 1 Turbo (OpenRouter) † | 89.6% | 0.461 | n/a |  |
| Elephant-1 9B (OpenRouter, paid) | 89.6% | 0.554 | n/a |  |
| GLiDE (Fastino) | 89.6% | 0.656 | n/a |  |
| HeyGen Decision 1 (OpenRouter) † | 89.6% | 0.662 | n/a |  |
| Span-02 (OpenRouter) † | 89.6% | 0.717 | n/a |  |
| Drex Max Finance (OpenRouter) † | 89.6% | 0.72 | n/a |  |
| Decisions Fast (OpenRouter) † | 89.6% | 0.835 | n/a |  |
| Drex v2.0 (OpenRouter) † | 89.6% | 0.856 | n/a |  |
| Elephant-1 9B (OpenRouter) † | 89.6% | 3.361 | n/a |  |
| winnow e4b (Ollaya) | **87.5%** | 8.138 | n/a |  |
| qwen3-reranker-8b (OpenRouter) † | 87.5% | 0.564 | n/a |  |
| decider 2B (local) | 87.5% | 0.067 | n/a |  |
| Decision 3.0 Mini 4.5B (local) | 87.5% | 0.077 | n/a |  |
| Decision 3.0 Flash 8.4B (local) | 87.5% | 0.083 | n/a |  |
| Clef (OpenRouter) | 87.5% | 0.37 | n/a |  |
| D1.2 (OpenRouter) | 87.5% | 0.409 | n/a |  |
| TypeLLM (hosted) † | 87.5% | 0.411 | n/a |  |
| GLiNER2.5-Decide | 85.4% | 0.412 | 61% | 0.476 |
| GLiNER2.5-Decide (Fastino) | 85.4% | 0.853 | 56% | 0.832 |
| Decider Flash V1.2 (OpenRouter) | 85.4% | 0.066 | n/a |  |
| Kev 4B (OpenRouter) † | 85.4% | 0.079 | n/a |  |
| Span-01 † | 85.4% | 0.440 | n/a |  |
| jevk5 4B (Ollaya) | 85.4% | 7.299 | n/a |  |
| credence 7.5B (Ollaya) | 85.4% | 6.775 | n/a |  |
| Intern-Decision 4B | 85.4% | 8.0 | n/a |  |
| Clef 2 (OpenRouter) | 85.4% | 0.282 | n/a |  |
| Sage2 (OpenRouter) (partial, 5/48 errors) | 85.4% | 0.55 | n/a |  |
| LingDT Decision Fast 1.0 (OpenRouter) † | 85.4% | 1.139 | n/a |  |
| GLiNER2.5-base | 83.3% | 0.111 | 61% | 0.135 |
| GLiNER2.5-base (Fastino) | 83.3% | 0.834 | 56% | 0.856 |
| Clef-flash (Workers AI) | 83.3% | 0.083 | n/a |  |
| decider 0.8B (local) | 83.3% | 2.144 | n/a |  |
| cohere-rerank-4-pro (OpenRouter) † | 83.3% | 0.418 | n/a |  |
| nli deberta-v3-large (Ollaya) | 83.3% | 0.369 | n/a |  |
| Decision 2.0 Kai 0.6B (local) | 83.3% | 0.640 | n/a |  |
| Decision 2.0 Sol 2B (local) | 83.3% | 2.578 | n/a |  |
| Decision 3.0 Edge 0.6B (local) | 83.3% | 2.745 | n/a |  |
| Decision 3.0 Lite 0.85B (local) | 83.3% | 5.354 | n/a |  |
| D1 3B (local) | 83.3% | 5.818 | n/a |  |
| D1-omni 600M (local) | 83.3% | 0.227 | n/a |  |
| decima 321M (Ollaya) | 83.3% | 0.256 | n/a |  |
| decima small 122M (Ollaya) | 83.3% | 0.103 | n/a |  |
| mxbai-rerank-large-v2 | 83.3% | 4.255 | n/a |  |
| Clef-flash (OpenRouter) | 83.3% | 0.4 | n/a |  |
| Joey 1 2B (OpenRouter) | 83.3% | 0.58 | n/a |  |
| gliclass-base | 81.2% | 0.110 | n/a |  |
| decision 0.75B (Ollaya) | 81.2% | 0.817 | n/a |  |
| gliclass-large | 81.2% | 0.411 | n/a |  |
| JevK5-Lite | 81.2% | 0.392 | n/a |  |
| snap 2B (Ollaya) | 81.2% | 2.995 | n/a |  |
| Intern-Decision 2B | 81.2% | 3.166 | n/a |  |
| GLiNER2.5-multi | 79.2% | 0.152 | **67%** | 0.180 |
| Tev1 4B (OpenRouter) | 79.2% | 0.081 | n/a |  |
| GLiNER2.5-multi (Fastino) | 79.2% | 0.831 | 61% | 0.849 |
| GLiFormer-large | 79.2% | 0.412 | 61% | 0.411 |
| AgentJev 0.6B (local) | 79.2% | 0.646 | n/a |  |
| Span-01 Lite † | 79.2% | 0.440 | n/a |  |
| voyage-rerank-2.5 (OpenRouter) † | 79.2% | 0.373 | n/a |  |
| Decision 2.0 Eos 0.8B (local) | 79.2% | 0.981 | n/a |  |
| Decision 2.0 Nox 4B (local) | 79.2% | 0.083 | n/a |  |
| qwen3-reranker-0.6b (OpenRouter) | 79.2% | 0.569 | n/a |  |
| cohere-rerank-5-pro (OpenRouter) | 79.2% | 0.628 | n/a |  |
| Intern-Decision 0.8B | 77.1% | 1.585 | n/a |  |
| Lumma-fev 9B | 77.1% | 0.083 | n/a |  |
| amazon-rerank-v1 (OpenRouter) | 77.1% | 0.573 | n/a |  |
| nemotron-rerank-1b-v2 | 75.0% | 0.838 | n/a |  |
| von-1.0 (option-marker) | 75.0% | 0.13 | n/a |  |
| nemotron-3.5-rerank-8b (OpenRouter) | 75.0% | 0.58 | n/a |  |
| voyage-rerank-3 (OpenRouter) † | 75.0% | 0.634 | n/a |  |
| Kev 0.8B (local) | 72.9% | 0.587 | n/a |  |
| bge-reranker-v2-m3 | 72.9% | 0.339 | n/a |  |
| MoJev 0.85B | 72.9% | 3.375 | n/a |  |
| GLiNER2.5-small | 70.8% | 0.043 | 33% | 0.053 |
| OpenThai 0.8B (local) | 70.8% | 0.504 | n/a |  |
| Laya typed-decisions | 70.8% | 1.243 | n/a |  |
| mxbai-rerank-base-v2 | 70.8% | 1.338 | n/a |  |
| cohere-rerank-4-fast (OpenRouter) † | 70.8% | 0.371 | n/a |  |
| cohere-rerank-5-fast (OpenRouter) | 70.8% | 0.591 | n/a |  |
| Laya (local) | 68.8% | 0.143 | n/a |  |
| Lumma-fev 4B | 68.8% | 2.921 | n/a |  |
| cohere-rerank-v3.5 (OpenRouter) † | 66.7% | 0.500 | n/a |  |
| nli modernbert-large (Ollaya) | 66.7% | 0.281 | n/a |  |
| GLiFormer-base | 66.7% | 0.139 | 56% | 0.145 |
| gliclass-modern-base | 66.7% | 0.051 | n/a |  |
| K2-Type 0.9B (local) | 66.7% | 0.601 | n/a |  |
| Laya multilingual (local) | 66.7% | 0.036 | n/a |  |
| voyage-rerank-2.5-lite (OpenRouter) † | 64.6% | 0.358 | n/a |  |
| voyage-rerank-3-lite (OpenRouter) † | 62.5% | 0.597 | n/a |  |
| GTE-rerank-ModernBERT-base | 60.4% | 0.183 | n/a |  |
| Lumma-fev 0.15B | 56.2% | 0.256 | n/a |  |
| Lumma-fev 0.6B | 54.2% | 0.587 | n/a |  |
| Clef (Workers AI) | 0.0% | n/a | n/a |  |
<!-- /gen:mixed-pool -->

### Measured cost per hosted run

The table uses spend reported by the provider. New rows show `n/a` when
spend is missing or zero without an explicit `:free` route. Legacy derived
values are flagged in the run metadata.

<!-- gen:cost -->
| System | 48-q run | 54-text run | $ / question |
|---|---|---|---|
| Span-01 Lite † | $0 | $0 | $0 (free tier) |
| Mercury Decide (OpenRouter) † | $0 | $0 | $0 (free tier) |
| GLiNER2.5-base / -multi / -Decide (Fastino) | $0.000026 | $0.000031 | $0.00000039 |
| Span-01 † | $0.000043 | $0.000040 | $0.0000009 |
| Decider Flash V1.2 (OpenRouter) | $0.000051 | $0.000062 | $0.0000011 |
| voyage-rerank-2.5-lite † | $0.000068 | $0.000115 | $0.0000014 |
| Kev 4B (OpenRouter) | $0.000072 | $0.000106 | $0.0000015 |
| Microsoft Decision-1 (OpenRouter) | $0.000103 | $0.000149 | $0.0000021 |
| Decider V1.1 27B (OpenRouter) | $0.000105 | $0.000127 | $0.0000022 |
| D1 (OpenRouter) † | $0.000130 | $0.000163 | $0.0000030 |
| voyage-rerank-2.5 † | $0.000170 | $0.000287 | $0.0000035 |
| Decider V1 27B (OpenRouter) | $0.000211 | $0.000254 | $0.0000044 |
| Tev1 4B (OpenRouter) | $0.000229 | $0.000269 | $0.0000050 |
| Clef-flash (Workers AI) | $0.00041 | $0.00078 | $0.0000086 |
| Clef-omni (Workers AI) | $0.00068 | $0.0013 | $0.000014 |
| Solar Decide Flash (OpenRouter) † | $0.00087 | $0.0010 | $0.0000181 |
| TypeLLM thinking (hosted) † | $0.0029 | $0.0027 | $0.000061 |
| qwen3-reranker-8b † | $0.0032 | $0.0036 | $0.0000667 |
| cohere-rerank-v3.5 † | $0.048 | $0.054 | $0.0010 |
| cohere-rerank-4-fast † | $0.096 | $0.108 | $0.0020 |
| cohere-rerank-4-pro † | $0.120 | $0.135 | $0.0025 |
| Decider Flash V1.3 (OpenRouter) | $0 | $0 | $0 (free tier) |
| Decider V1.3 27B (OpenRouter) | $0 | $0 | $0 (free tier) |
| Elephant-1 9B (OpenRouter) † | $0 | $0 | $0 (free tier) |
| LingDT Decision Fast 1.0 (OpenRouter) † | $0 | $0 | $0 (free tier) |
| raven-1 (OpenRouter) † | $0 | $0 | $0 (free tier) |
| Celeris 1.1 Decision (OpenRouter) † | $0.000022 | $0.000026 | $0.00000046 |
| voyage-rerank-3-lite (OpenRouter) † | $0.000034 | $0.000083 | $0.00000071 |
| cohere-rerank-5-fast (OpenRouter) | $0.000046 | $0.000109 | $0.00000095 |
| Joey 1 2B (OpenRouter) | $0.00005 | $0.000059 | $0.00000103 |
| D1.1 (OpenRouter) † | $0.00005 | $0.000064 | $0.00000104 |
| D1.2 (OpenRouter) | $0.00005 | $0.000064 | $0.00000104 |
| D1.3 (OpenRouter) | $0.00005 | $0.000064 | $0.00000104 |
| Span-02 (OpenRouter) † | $0.000056 | $0.000066 | $0.00000117 |
| Guardian 1 Decider (OpenRouter) | $0.000079 | $0.000097 | $0.00000165 |
| voyage-rerank-3 (OpenRouter) † | $0.000086 | $0.000208 | $0.00000178 |
| Drex v2.0 (OpenRouter) † | $0.00009 | $0.000125 | $0.00000188 |
| Decider V1.2 27B (OpenRouter) | $0.000092 | $0.000124 | $0.00000191 |
| SubQ Snap 1.3 (OpenRouter) † | $0.000092 | $0.000111 | $0.00000191 |
| Microsoft Decision-1.1 (OpenRouter) | $0.000104 | $0.000129 | $0.00000217 |
| D1-ultra (OpenRouter) † | $0.000105 | $0.000171 | $0.00000219 |
| D1.2-ultra (OpenRouter) | $0.000105 | $0.000135 | $0.00000219 |
| D1.3-ultra (OpenRouter) | $0.000105 | $0.000135 | $0.00000219 |
| cohere-rerank-5-pro (OpenRouter) | $0.000108 | $0.000207 | $0.00000226 |
| nemotron-3.5-rerank-8b (OpenRouter) | $0.000156 | $0.000314 | $0.00000325 |
| Elephant-1 9B (OpenRouter, paid) | $0.000174 | $0.000207 | $0.00000362 |
| Groundhog 1 26B-A4B (OpenRouter) | $0.000176 | $0.000205 | $0.00000366 |
| Reflex (OpenRouter) † | $0.000208 | $0.000251 | $0.00000434 |
| Drex Max v2 (OpenRouter) | $0.00026 | $0.000316 | $0.00000542 |
| Drex Max Finance (OpenRouter) † | $0.000275 | $0.000333 | $0.00000572 |
| Clef-flash (OpenRouter) | $0.000275 | $0.000315 | $0.00000573 |
| Drex Max (OpenRouter) | $0.000283 | $0.000342 | $0.0000059 |
| Nemotron 3.5 Decision 8B (OpenRouter) | $0.000306 | $0.000367 | $0.00000637 |
| Jev 1.16 (OpenRouter) † | $0.000312 | $0.000361 | $0.0000065 |
| Gemini Decision 2 (OpenRouter) † | $0.000418 | $0.000501 | $0.00000871 |
| Classify-1 (OpenRouter) | $0.000471 (partial, 2/48 errors) | $0.000062 (partial, 48/54 errors) | $0.00000981 |
| Gemini Decision 1 (OpenRouter) † | $0.000487 | $0.000576 | $0.00001016 |
| Sage2 (OpenRouter) | $0.00049 (partial, 5/48 errors) | $0.00058 | $0.00001021 |
| Mammoth 1 27B (OpenRouter) | $0.000496 | $0.000591 | $0.00001034 |
| Bison 1 31B (OpenRouter) | $0.000502 | $0.000587 | $0.00001046 |
| GPT-6 Luna Decisions (OpenRouter) † | $0.000596 | $0.000759 | $0.00001241 |
| Jev 1.13 (OpenRouter) † | $0.000624 | $0.000722 | $0.000013 |
| Jev 1.14 (OpenRouter) † | $0.000624 | $0.000722 | $0.000013 |
| HeyGen Decision 1 Turbo (OpenRouter) † | $0.000662 | $0.000567 | $0.00001379 |
| Solar Decide (OpenRouter) † | $0.000834 | $0.001 | $0.00001738 |
| HeyGen Decision 1 (OpenRouter) † | $0.001054 | $0.000882 | $0.00002196 |
| Clef-omni (OpenRouter) | $0.001065 | $0.001266 | $0.00002218 |
| Clef (OpenRouter) | $0.00139 | $0.001593 | $0.00002896 |
| Clef 2 (OpenRouter) | $0.001738 | $0.001989 | $0.00003621 |
| qwen3-reranker-0.6b (OpenRouter) | $0.002829 | $0.003231 | $0.00005894 |
| amazon-rerank-v1 (OpenRouter) | $0.048 | $0.054 | $0.001 |
| Decisions Fast (OpenRouter) † | $0.048 | $0.054 | $0.001 |
| Clef (Workers AI) | n/a | $0.0021 | n/a |
| Drex v1.5 (OpenRouter) | n/a | $0.000101 | n/a |
| GLiDE (Fastino) | n/a | $0.00071 | n/a |
| Jev (cloud, jev-1.14.0) | n/a | $0.00027 | n/a |
| TypeLLM (hosted) † | n/a | $0.00017 | n/a |
<!-- /gen:cost -->

### Calibration (mixed pool)

Lower is better for both columns. Brier is the mean per-item multiclass
Brier over the mixed-pool questions and needs the model's full option
distribution; ECE is the 10-bin expected calibration error on the picked
label's own probability. Only runs that stored probabilities appear —
systems benched before probabilities were captured have none — and the
board's model pages show the same values.

<!-- gen:calibration -->
| System | Accuracy | Brier ↓ | ECE ↓ |
|---|---|---|---|
| HeyGen Decision 1 (OpenRouter) † | 89.6% | 0.159 | 0.039 |
| GPT-6 Luna Decisions (OpenRouter) † | 93.8% | 0.054 | 0.039 |
| Jev 1.16 (OpenRouter) † | 91.7% | 0.095 | 0.040 |
| Clef 2 (OpenRouter) | 85.4% | 0.226 | 0.040 |
| Groundhog 1 26B-A4B (OpenRouter) | 91.7% | 0.157 | 0.050 |
| Bison 1 31B (OpenRouter) | 91.7% | 0.128 | 0.050 |
| Microsoft Decision-1.1 (OpenRouter) | 97.9% | 0.044 | 0.052 |
| Sage2 (OpenRouter) (partial, 5/48 errors) | 85.4% | 0.077 | 0.053 |
| Decision 3.0 Flash 8.4B (local) | 87.5% | n/a | 0.054 |
| raven-1 (OpenRouter) † | 91.7% | 0.102 | 0.058 |
| Nemotron 3.5 Decision 8B (OpenRouter) | 97.9% | 0.057 | 0.059 |
| Solar Decide (OpenRouter) † | 91.7% | 0.145 | 0.066 |
| Drex Max v2 (OpenRouter) | 91.7% | 0.159 | 0.067 |
| Mammoth 1 27B (OpenRouter) | 97.9% | 0.049 | 0.069 |
| D1.2 (OpenRouter) | 87.5% | 0.167 | 0.069 |
| D1-ultra (OpenRouter) † | 91.7% | 0.137 | 0.072 |
| Elephant-1 9B (OpenRouter, paid) | 89.6% | 0.198 | 0.074 |
| Decider V1.3 27B (OpenRouter) | 95.8% | 0.097 | 0.075 |
| SubQ Snap 1.3 (OpenRouter) † | 91.7% | 0.140 | 0.075 |
| Decider Flash V1.3 (OpenRouter) | 89.6% | 0.152 | 0.075 |
| Guardian 1 Decider (OpenRouter) | 91.7% | 0.112 | 0.075 |
| Jev 1.14 (OpenRouter) † | 95.8% | 0.082 | 0.076 |
| Jev 1.13 (OpenRouter) † | 95.8% | 0.065 | 0.076 |
| Celeris 1.1 Decision (OpenRouter) † | 89.6% | 0.152 | 0.077 |
| Decider V1.2 27B (OpenRouter) | 91.7% | 0.146 | 0.079 |
| Decisions Fast (OpenRouter) † | 89.6% | 0.163 | 0.082 |
| Clef (OpenRouter) | 87.5% | 0.200 | 0.085 |
| LingDT Decision Fast 1.0 (OpenRouter) † | 85.4% | 0.211 | 0.086 |
| Decision 3.0 Mini 4.5B (local) | 87.5% | n/a | 0.086 |
| D1.2-ultra (OpenRouter) | 91.7% | 0.146 | 0.088 |
| D1.3 (OpenRouter) | 89.6% | 0.155 | 0.089 |
| D1.3-ultra (OpenRouter) | 91.7% | 0.147 | 0.093 |
| Drex Max (OpenRouter) | 93.8% | 0.108 | 0.094 |
| Clef-omni (OpenRouter) | 89.6% | 0.167 | 0.096 |
| Gemini Decision 1 (OpenRouter) † | 97.9% | 0.079 | 0.098 |
| Lumma-fev 9B | 77.1% | n/a | 0.099 |
| HeyGen Decision 1 Turbo (OpenRouter) † | 89.6% | 0.169 | 0.101 |
| Gemini Decision 2 (OpenRouter) † | 95.8% | 0.069 | 0.104 |
| Decision 2.0 Lux 9B (local) | 91.7% | n/a | 0.117 |
| Joey 1 2B (OpenRouter) | 83.3% | 0.296 | 0.126 |
| Classify-1 (OpenRouter) (partial, 2/48 errors) | 91.7% | 0.133 | 0.136 |
| Decision 2.0 Nox 4B (local) | 79.2% | n/a | 0.139 |
| Clef-flash (OpenRouter) | 83.3% | 0.251 | 0.160 |
| decider 2B (local) | 87.5% | n/a | 0.201 |
| von-1.0 (option-marker) | 75.0% | n/a | 0.215 |
| Laya multilingual (local) | 66.7% | n/a | 0.236 |
| voyage-rerank-3-lite (OpenRouter) † | 62.5% | n/a | 0.317 |
| cohere-rerank-5-fast (OpenRouter) | 70.8% | n/a | 0.415 |
| voyage-rerank-3 (OpenRouter) † | 75.0% | n/a | 0.444 |
| nemotron-3.5-rerank-8b (OpenRouter) | 75.0% | n/a | 0.457 |
| amazon-rerank-v1 (OpenRouter) | 77.1% | n/a | 0.479 |
| qwen3-reranker-0.6b (OpenRouter) | 79.2% | n/a | 0.487 |
| cohere-rerank-5-pro (OpenRouter) | 79.2% | n/a | 0.497 |
<!-- /gen:calibration -->

## Multilingual benchmark (9 languages, no English)

The same 54 parallel texts per system; tiers are the language grouping
(popular / medium / rare scripts). Partial runs include request failures.
High error rates can dominate the score, as happened with Classify-1.

<!-- gen:multilingual -->
| System | Popular | Medium | Rare | All |
|---|---|---|---|---|
| Jev (cloud, jev-1.14.0) | **100%** | **100%** | **100%** | **100%** |
| jevk5 4B (Ollaya) | 100% | 100% | 100% | **100%** |
| Solar Decide (OpenRouter) † | 100% | 100% | 100% | **100%** |
| Solar Decide Flash (OpenRouter) † | 100% | 100% | 100% | **100%** |
| Clef (Workers AI) | 100% | 100% | 100% | **100%** |
| Clef-flash (Workers AI) | 100% | 100% | 100% | **100%** |
| GLiDE (Fastino) | 100% | 100% | 100% | **100%** |
| TypeLLM (hosted) † | 100% | 100% | 100% | **100%** |
| TypeLLM thinking (hosted) † | 100% | 100% | 100% | **100%** |
| Decider V1 27B (OpenRouter) | 100% | 100% | 100% | **100%** |
| Decider V1.1 27B (OpenRouter) | 100% | 100% | 100% | **100%** |
| D1 (OpenRouter) † | 100% | 100% | 100% | **100%** |
| Tev1 4B (OpenRouter) | 100% | 100% | 100% | **100%** |
| Mercury Decide (OpenRouter) † | 100% | 100% | 100% | **100%** |
| Microsoft Decision-1 (OpenRouter) | 100% | 100% | 100% | **100%** |
| Decider V1.2 27B (OpenRouter) | 100% | 100% | 100% | **100%** |
| D1-ultra (OpenRouter) † | 100% | 100% | 100% | **100%** |
| Elephant-1 9B (OpenRouter) † | 100% | 100% | 100% | **100%** |
| GPT-6 Luna Decisions (OpenRouter) † | 100% | 100% | 100% | **100%** |
| Bison 1 31B (OpenRouter) | 100% | 100% | 100% | **100%** |
| Celeris 1.1 Decision (OpenRouter) † | 100% | 100% | 100% | **100%** |
| Clef (OpenRouter) | 100% | 100% | 100% | **100%** |
| D1.1 (OpenRouter) † | 100% | 100% | 100% | **100%** |
| D1.2 (OpenRouter) | 100% | 100% | 100% | **100%** |
| D1.2-ultra (OpenRouter) | 100% | 100% | 100% | **100%** |
| D1.3 (OpenRouter) | 100% | 100% | 100% | **100%** |
| D1.3-ultra (OpenRouter) | 100% | 100% | 100% | **100%** |
| Decider Flash V1.3 (OpenRouter) | 100% | 100% | 100% | **100%** |
| Decider V1.3 27B (OpenRouter) | 100% | 100% | 100% | **100%** |
| Decision 2.0 Lux 9B (local) | 100% | 100% | 100% | **100%** |
| Decision 2.0 Nox 4B (local) | 100% | 100% | 100% | **100%** |
| Decision 3.0 Flash 8.4B (local) | 100% | 100% | 100% | **100%** |
| Decision 3.0 Mini 4.5B (local) | 100% | 100% | 100% | **100%** |
| Drex Max (OpenRouter) | 100% | 100% | 100% | **100%** |
| Drex Max Finance (OpenRouter) † | 100% | 100% | 100% | **100%** |
| Drex Max v2 (OpenRouter) | 100% | 100% | 100% | **100%** |
| Elephant-1 9B (OpenRouter, paid) | 100% | 100% | 100% | **100%** |
| Gemini Decision 1 (OpenRouter) † | 100% | 100% | 100% | **100%** |
| Gemini Decision 2 (OpenRouter) † | 100% | 100% | 100% | **100%** |
| Groundhog 1 26B-A4B (OpenRouter) | 100% | 100% | 100% | **100%** |
| Guardian 1 Decider (OpenRouter) | 100% | 100% | 100% | **100%** |
| HeyGen Decision 1 (OpenRouter) † | 100% | 100% | 100% | **100%** |
| HeyGen Decision 1 Turbo (OpenRouter) † | 100% | 100% | 100% | **100%** |
| Jev 1.13 (OpenRouter) † | 100% | 100% | 100% | **100%** |
| Jev 1.14 (OpenRouter) † | 100% | 100% | 100% | **100%** |
| Jev 1.16 (OpenRouter) † | 100% | 100% | 100% | **100%** |
| Mammoth 1 27B (OpenRouter) | 100% | 100% | 100% | **100%** |
| Microsoft Decision-1.1 (OpenRouter) | 100% | 100% | 100% | **100%** |
| raven-1 (OpenRouter) † | 100% | 100% | 100% | **100%** |
| Reflex (OpenRouter) † | 100% | 100% | 100% | **100%** |
| Sage2 (OpenRouter) | 100% | 100% | 100% | **100%** |
| SubQ Snap 1.3 (OpenRouter) † | 100% | 100% | 100% | **100%** |
| winnow e4b (Ollaya) | 100% | 100% | 94% | 98% |
| Span-01 † | 100% | 100% | 94% | 98% |
| Kev 4B (OpenRouter) † | 100% | 100% | 94% | 98% |
| Intern-Decision 4B | 100% | 100% | 94% | 98% |
| credence 7.5B (Ollaya) | 100% | 100% | 94% | 98% |
| Clef-omni (Workers AI) | 100% | 100% | 94% | 98% |
| Drex v1.5 (OpenRouter) | 100% | 100% | 94% | 98% |
| Decider Flash V1.2 (OpenRouter) | 100% | 100% | 94% | 98% |
| Drex v2.0 (OpenRouter) † | 100% | 100% | 94% | 98% |
| Lumma-fev 9B | 100% | 100% | 94% | 98% |
| Span-02 (OpenRouter) † | 94% | 100% | 100% | 98% |
| qwen3-reranker-8b (OpenRouter) † | 100% | 100% | 89% | 96% |
| Lumma-fev 4B | 100% | 100% | 89% | 96% |
| arbiter 4B (Ollaya) | 100% | 100% | 89% | 96% |
| Clef-flash (OpenRouter) | 100% | 100% | 89% | 96% |
| Clef-omni (OpenRouter) | 89% | 100% | 94% | 94% |
| Decision 3.0 Nano 2B (local) | 100% | 100% | 78% | 93% |
| decima 321M (Ollaya) | 100% | 100% | 78% | 93% |
| Nemotron 3.5 Decision 8B (OpenRouter) | 100% | 100% | 78% | 93% |
| Intern-Decision 2B | 100% | 100% | 72% | 91% |
| D1 3B (local) | 100% | 100% | 72% | 91% |
| snap 2B (Ollaya) | 100% | 100% | 72% | 91% |
| GLiNER2.5-multi (mDeBERTa) | 100% | 100% | 67% | 89% |
| GLiNER2.5-multi (Fastino) | 100% | 100% | 67% | 89% |
| decision 0.75B (Ollaya) | 100% | 94% | 72% | 89% |
| Intern-Decision 0.8B | 94% | 94% | 78% | 89% |
| decider 2B (local) | 100% | 100% | 67% | 89% |
| Joey 1 2B (OpenRouter) | 100% | 100% | 67% | 89% |
| Span-01 Lite † | 100% | 100% | 61% | 87% |
| Decision 3.0 Lite 0.85B (local) | 100% | 100% | 61% | 87% |
| Clef 2 (OpenRouter) | 83% | 94% | 83% | 87% |
| Decisions Fast (OpenRouter) † | 89% | 72% | 94% | 85% |
| decider 0.8B (local) | 100% | 100% | 50% | 83% |
| OpenThai 0.8B (local) | 100% | 100% | 50% | 83% |
| MoJev 0.85B | 100% | 100% | 50% | 83% |
| Decision 2.0 Sol 2B (local) | 100% | 100% | 50% | 83% |
| mxbai-rerank-large-v2 | 100% | 100% | 50% | 83% |
| K2-Type 0.9B (local) | 100% | 94% | 56% | 83% |
| cohere-rerank-4-pro (OpenRouter) † | 100% | 89% | 61% | 83% |
| gliclass-large | 100% | 89% | 56% | 81% |
| Decision 2.0 Eos 0.8B (local) | 89% | 89% | 61% | 80% |
| Kev 0.8B (local) | 94% | 89% | 50% | 78% |
| JevK5-Lite | 100% | 89% | 44% | 78% |
| nemotron-3.5-rerank-8b (OpenRouter) | 83% | 83% | 67% | 78% |
| Laya Router (mmBERT) | 89% | 94% | 44% | 76% |
| voyage-rerank-3 (OpenRouter) † | 89% | 83% | 56% | 76% |
| Decision 2.0 Kai 0.6B (local) | 94% | 83% | 44% | 74% |
| voyage-rerank-2.5 (OpenRouter) † | 83% | 78% | 61% | 74% |
| nemotron-rerank-1b-v2 | 89% | 72% | 61% | 74% |
| cohere-rerank-5-fast (OpenRouter) | 100% | 89% | 28% | 72% |
| Laya multilingual (local) | 89% | 83% | 44% | 72% |
| LingDT Decision Fast 1.0 (OpenRouter) † | 89% | 89% | 39% | 72% |
| nli deberta-v3-large (Ollaya) | 89% | 78% | 39% | 69% |
| GLiNER2.5-Decide | 89% | 83% | 33% | 69% |
| GLiNER2.5-Decide (Fastino) | 89% | 83% | 33% | 69% |
| decima small 122M (Ollaya) | 72% | 67% | 67% | 69% |
| gliclass-base | 94% | 67% | 39% | 67% |
| bge-reranker-v2-m3 | 67% | 67% | 67% | 67% |
| amazon-rerank-v1 (OpenRouter) | 78% | 78% | 44% | 67% |
| cohere-rerank-v3.5 (OpenRouter) † | 67% | 67% | 67% | 65% |
| voyage-rerank-2.5-lite (OpenRouter) † | 94% | 61% | 39% | 65% |
| Decision 3.0 Edge 0.6B (local) | 94% | 72% | 28% | 65% |
| GLiFormer-large | 94% | 61% | 33% | 63% |
| AgentJev 0.6B (local) | 83% | 83% | 22% | 63% |
| Laya typed-decisions | 100% | 44% | 33% | 59% |
| cohere-rerank-5-pro (OpenRouter) | 67% | 67% | 39% | 57% |
| GLiNER2.5-base | 89% | 50% | 28% | 56% |
| GLiNER2.5-base (Fastino) | 89% | 50% | 28% | 56% |
| cohere-rerank-4-fast (OpenRouter) † | 72% | 61% | 33% | 56% |
| qwen3-reranker-0.6b (OpenRouter) | 72% | 67% | 28% | 56% |
| voyage-rerank-3-lite (OpenRouter) † | 67% | 67% | 33% | 56% |
| GLiFormer-base | 83% | 44% | 33% | 54% |
| D1-omni 600M (local) | 83% | 39% | 33% | 52% |
| von-1.0 (option-marker) | 72% | 33% | 39% | 48% |
| mxbai-rerank-base-v2 | 56% | 50% | 39% | 48% |
| nli modernbert-large (Ollaya) | 61% | 39% | 39% | 46% |
| GTE-rerank-ModernBERT-base | 61% | 33% | 39% | 44% |
| gliclass-modern-base | 44% | 33% | 39% | 39% |
| Lumma-fev 0.6B | 28% | 39% | 44% | 37% |
| GLiNER2.5-small | 56% | 22% | 28% | 35% |
| Lumma-fev 0.15B | 39% | 33% | 33% | 35% |
| Classify-1 (OpenRouter) (partial, 48/54 errors) | 6% | 0% | 28% | 11% |
<!-- /gen:multilingual -->

## Layout

```
catalog/    curated data: models, providers, tracks, languages, machines
suites/     versioned question pools (parallel items, hashed)
runs/       append-only run records (CI-enforced)
bench/      TS benchmark: adapters, scorers, CLI
runners/    Python model servers, one uv project per dependency island
packages/   schema (Zod SSOT) + lake (aggregation to build/)
apps/       board (static) + cloud (BYOK tryer) + local (runner tryer)
docs/       methodology, adding-a-model, the restructure plan
legacy/     the v0 code (frozen; deleted at the end of the restructure)
```

Machine: `seoul` (this desktop — Ultra 9 185H, 32 GB, no discrete GPU;
amortised $/h recorded per machine file). Secrets stay in the
environment; the bench never writes them to runs.
