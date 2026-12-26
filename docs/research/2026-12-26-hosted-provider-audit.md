# Hosted provider audit · 26 December 2026

This is the pre-integration snapshot. The [provider guide](../hosted-providers.md)
tracks the resulting adapters and verification status.

Compared the hosted catalog and adapters at `387b111` (v1.3.0, December 21)
with public model lists, endpoint metadata, schemas and vendor documentation.
“Missing” means absent from this checkout. Some opportunities predate the
last release. No keys, inference calls, account settings or benchmark results
were used to establish availability. Prices below are vendor quotes in USD
per million input tokens unless otherwise stated. Preserve the [cost and
calibration rules](../methodology.md) for new runs.

## What to do first

1. **Check retention before accepting user prompts.** Fastino defaults to
   storing requests and TypeSafe requires an organization setting. Both can
   currently get an unconditional green badge in the [tryer](../../apps/cloud/src/app.tsx).
2. **Review stale routes.** OpenRouter lists a December 28 end date for
   Decider Flash v1.2. Several other active deployment IDs already return
   404 on metadata lookup. The table below separates these from renames.
3. **Benchmark SubQ Snap 1.3 first.** It adds a decision family through
   an existing provider. For a new direct provider, prioritize Modaic Mo 2.1.
   Vercel offers the most overlap for comparing the same model across hosts.
4. **For span extraction, start with Fastino GLiNER2 and Knowledgator.**
   Clairic Flash needs typed extraction support before it can be scored.

## Existing providers

### OpenRouter

**Subquadratic** appears in the [decision catalog](https://openrouter.ai/api/v1/models?output_modalities=decisions)
with a December 21 UTC `created` timestamp. The [endpoint record](https://openrouter.ai/api/v1/models/subquadratic/subq-snap-1.3/endpoints)
for `subquadratic/subq-snap-1.3` lists 393,216 tokens, text and image input,
$0.02 text, $0.04 image and free output. It was absent from the [ZDR
list](https://openrouter.ai/api/v1/endpoints/zdr). [SubQ's integration
guide](https://docs.subq.ai/cookbook/integrations/openrouter/) uses
`POST /api/v1/decisions`. Test that path with the existing keyed choice
parser. Availability on the benchmark's `/systemone` path is unverified.
The [native promotion](https://docs.subq.ai/using-the-api/models/) ends
December 27 at 11:59 pm PST. Recheck each route's price independently.

The other unmatched versioned judgment IDs were
[typesafe/jev-1.13](https://openrouter.ai/api/v1/models/typesafe/jev-1.13/endpoints)
and [typesafe/jev-1.14](https://openrouter.ai/api/v1/models/typesafe/jev-1.14/endpoints).
Both are already versions of [Jev](../../catalog/models/typesafe/jev.yaml).
Adding OpenRouter deployments could isolate host differences. Exclude moving
`~…-latest` aliases from the new-model queue.

#### Route health

[Perplexity's listing](https://openrouter.ai/perplexity) and the public
decision feed give **December 28, 2026** for
`perplexity/pplx-decider-flash-v1.2`. The non-Flash v1.2 record had no
expiration date. Flash v1.3 `:free` already has its own deployment.

The following active catalog IDs were absent from the relevant model list
**and** returned 404 for `GET /api/v1/models/{id}/endpoints`. Each row links
an example. These are route-level observations. Confirm with the provider
before retiring an entry, especially when paid and free variants coexist.

| Provider namespace | Missing IDs within that namespace | What remains listed |
|---|---|---|
| [baseten](https://openrouter.ai/api/v1/models/baseten/elephant-1:free/endpoints) | `elephant-1:free` | Paid `elephant-1` |
| [inception](https://openrouter.ai/api/v1/models/inception/mercury-decide:free/endpoints) | `mercury-decide:free` | No matching decision entry found |
| [liquid](https://openrouter.ai/api/v1/models/liquid/d1.2-ultra/endpoints) | `d1`, `d1.1`, `d1.2-ultra` | `d1-ultra`, `d1.2`, `d1.3`, `d1.3-ultra` |
| [nace-ai](https://openrouter.ai/api/v1/models/nace-ai/drex-max/endpoints) | `drex-v1.5`, `drex-v2.0`, `drex-max`, `drex-max-finance` | `drex-max-v2` |
| [nvidia](https://openrouter.ai/api/v1/models/nvidia/nemotron-3.5-decision-8b:free/endpoints) | `nemotron-3.5-decision-8b:free`, `nemotron-3.5-rerank-8b:free` | Both paid routes |
| [perplexity](https://openrouter.ai/api/v1/models/perplexity/pplx-decider-v1.1-27b/endpoints) | `pplx-decider-v1-27b`, `pplx-decider-v1.1-27b` | v1.2 and free v1.3 variants |
| [togethercomputer](https://openrouter.ai/api/v1/models/togethercomputer/tev1-4b-experimental/endpoints) | `tev1-4b-experimental` | No matching decision entry found |

The [rerank list](https://openrouter.ai/api/v1/rerank/models) had no new
family after resolving [Voyage 2.5](https://openrouter.ai/api/v1/models/voyageai/rerank-2.5/endpoints)
and [2.5 Lite](https://openrouter.ai/api/v1/models/voyageai/rerank-2.5-lite/endpoints).
Those lookups returned `mongodb/rerank-2.5` and `mongodb/rerank-2.5-lite`.
Confirm POST alias support separately. Cohere 4/5 and MongoDB 3/Lite are
listed and already cataloged, superseding the gateway access assumptions
in [November's pending list](../pending-access.md). Native access remains separate.

#### API and routing changes

- [Decisions v1](https://openrouter.ai/blog/announcements/decisions-api-v1/)
  launched December 15. It combines judgments and typed extractions in one
  keyed `questions` map. The [OpenAPI schema](https://openrouter.ai/openapi.json)
  still documents `/systemone` separately. The [adapter](../../bench/src/providers/openrouter.ts)
  posts there, despite [provider YAML](../../catalog/providers/openrouter.yaml)
  mentioning chat completions. Keep working deployments on their tested path.
- The [December round](../../CHANGELOG.md) reports rejection of null option
  descriptions by Parallel and ScaleDown. The general choice schema permits
  null. Try a scoped test with each label repeated as its description and
  record the prompt change. [Parallel](https://openrouter.ai/api/v1/models/parallel/decisions-fast/endpoints)
  is $0.001 per request. Its `:free` lookup returned 404. [Raven](https://openrouter.ai/api/v1/models/langchain/raven-1:free/endpoints)
  still has an endpoint, so retry the previous 429 separately. [Jev Router](https://openrouter.ai/api/v1/models/typesafe/jev-router/endpoints)
  reports text output and no endpoints.
- The [extraction filter](https://openrouter.ai/api/v1/models?endpoints=/api/alpha/extractions)
  surfaced uncataloged `scaledown/extract` and
  `inference-net/schematron-v2-{small,turbo}` via alpha. Check v1 support
  per model. Clairic appears in the decisions modality feed and the alpha
  extraction filter, but was absent from the [v1 endpoint filter](https://openrouter.ai/api/v1/models?endpoints=/api/v1/decisions)
  despite the launch guide. Validate before assuming v1 routing.
- A model can have mixed retention routes. For example, [Jev 1.16](https://openrouter.ai/api/v1/models/typesafe/jev-1.16/endpoints)
  lists `typesafe/zdr` and `typesafe`, while only the former matched the
  public ZDR list. [Gemini Decision 2](https://openrouter.ai/api/v1/models/google/gemini-decision-2/endpoints)
  likewise had a match for `google-vertex/global` only, alongside a separate
  `google-ai-studio` route. [Luna Decisions](https://openrouter.ai/api/v1/models/openai/gpt-6-luna-decisions/endpoints)
  appeared in that list despite its historical warning. The adapter sends
  no routing policy. Check account settings and the [Safety Retention
  exception](https://openrouter.ai/docs/guides/features/zdr) before promising
  zero retention. Preserve historical flags.
- List and endpoint prices can differ. The model feed quotes $0.24 for
  Clef. The [endpoint](https://openrouter.ai/api/v1/models/cloudflare/clef/endpoints)
  quotes $0.192 with a 20% discount, matching the deployment note.

### Fastino

The [OpenAPI document](https://api.fastino.ai/openapi.json) sets
`store: true` by default in both `SystemOneRequest` and
`ChatCompletionRequest`. Neither [Fastino chat](../../bench/src/providers/fastino.ts)
nor [shared System One](../../bench/src/providers/systemone.ts) sets it.
Send `store: false` specifically for Fastino and verify the outcome on each
contract. System One documents `X-Fastino-Data-Retention` and keeps billing
metadata. The catalog's `supports_zdr` indicates capability.

- [Base model metadata](https://api.fastino.ai/v1/base-models) now describes
  `fastino/GLiDE` as 27B, 196,608 context, image-capable and $0.04, versus
  the [October entry](../../catalog/models/fastino/glide.yaml)'s text,
  40k and $0.15. The base slug has inference enabled. The size-suffixed
  GLiDE entries have `supports_inference: false`. Keep those off the
  hosted queue until that changes. The chat-oriented [models list](https://api.fastino.ai/v1/models)
  alone misses the base GLiDE.
- Both lists include `fastino/gliner2-base-v1`, `fastino/gliner2-large-v1`,
  `fastino/gliner2-multi-v1` and `fastino/gliner2-multi-large-v1`.
  All advertise entities and classification at $0.03. Try the multilingual
  large checkpoint first with `fastino.chat`. Check span offsets and
  threshold handling before running the graded pool.

### TypeSafe and TypeLLM

- [TypeSafe](https://docs.typesafe.ai/models.md) maps `jev-latest` to
  `jev-1.14.0` and `jev-preview` to `jev-1.16.0`. The latter has support
  through at least December 16, 2028. Direct pricing rises from $0.021 to
  $0.042 on January 1, 2027 UTC. Add an explicit direct 1.16 deployment
  alongside 1.14. Use the bare native ID as its endpoint slug because
  the catalog's 1.16 version currently carries the OpenRouter ID.
  [TypeSafe's policy](https://help.typesafe.ai/articles/5974925716) requires
  enabling ZDR. [US-only processing](https://typesafe.ai/blog/jev-1-16)
  has a separate host and a 10% premium.
- [TypeLLM's public changelog](https://typellm.ai/docs/changelog) tops out
  at 0.7.3 (October 25). The models endpoint returned 401 without a key.
  [Pricing](https://typellm.ai/pricing) agrees with the catalog. Both
  deployments select `typellm-latest`. The current [adapter](../../bench/src/providers/typellm.ts)
  never sends the [per-question thinking flag](https://typellm.ai/docs/api)
  or budget. Add a request-body test before comparing modes again.
  Evaluate `return_probabilities` separately because option permutations
  can change both latency and the prediction.

### Cloudflare Workers AI

[Clairic Flash](https://developers.cloudflare.com/workers-ai/models/clairic-flash/)
is missing. It is a preview extractor at $0.10 versus $0.24 for direct
[Clairic](https://developers.cloudflare.com/workers-ai/models/clairic/).
Both support vision and 65,536 tokens. Their `fields` request and typed
answers require dedicated mapping. The existing Clairic entry points to
`workers-ai.clef`, which sends `questions` and reads choice, noul or score.
Account for repeated input across extraction passes. There is no typed
extraction suite or scorer in this checkout.

[Clef Flash](https://developers.cloudflare.com/workers-ai/models/clef-flash/)
now documents images and video beyond the catalog's text claim. For the
existing text pools, [BGE Reranker Base v2](https://developers.cloudflare.com/workers-ai/models/bge-reranker-base-v2/)
is a candidate with existing Workers AI credentials. Map `query`, `contexts`
and `top_k` back to the original option indexes.

## Providers missing from the registry

These are integration candidates ranked by what they add to this benchmark.
An API resembling System One can share the request and answer logic, but
each host needs its own credential wiring. Check browser CORS and vendor key
restrictions separately before exposing a provider in the tryer.

### Decision models

| Priority | Provider and evidence | Suggested test |
|---|---|---|
| First | [Modaic](https://docs.modaic.dev/docs/model-apis/overview) | Send `mo-2.1` to `https://api.modaic.dev/v1/systemone`. It supports choice plus number, text, datetime and span questions. Keep custom training out of the zero-shot comparison. |
| First | [Vercel AI Gateway](https://vercel.com/docs/ai-gateway/sdks-and-apis/typesafe) | Use `/typesafe/v1/systemone` with a gateway key. The [compatible list](https://ai-gateway.vercel.sh/typesafe/v1/models) includes `convaiinnovations/laya`, `modaic/mo`, `liquid/d1.2-ultra` and Snap. Verify upstream revision before pairing with local Laya or direct Mo 2.1. These [gateway listings](https://ai-gateway.vercel.sh/v1/models) show `zdr: none` for those routes. |
| First | [Alibaba Cloud Model Studio](https://www.alibabacloud.com/help/en/model-studio/decision-model-api) | Try `decision-model` on the regional workspace's `/compatible-mode/v1/systemone` with a DashScope key. Verify returned labels and distributions on multilingual items. |
| First | [meraGPT](https://meragpt.com/docs/decider) and [Bespoke Labs](https://github.com/bespokelabsai/nimble/blob/main/plugins/nimble/skills/nimble/SKILL.md) | Revisit the pending list. Pin `decider-1.1` on meragpt.com and test `nimble-v4.1-max` on api.bespokelabs.ai. Both document `/v1/systemone`. Keep the Bespoke key server-side as its guide requires. |
| Host comparison | [Subquadratic direct](https://docs.subq.ai/using-the-api/make-a-decision/) | `subq-snap-1.3` at `https://api.subq.ai/v1/systemone`. Check [organization retention](https://docs.subq.ai/using-the-api/data-retention/) independently from OpenRouter. |
| Host comparison | [DigitalOcean](https://docs.digitalocean.com/products/inference/how-to/use-system-one-api/), [Upstage](https://console.upstage.ai/api/systemone), [Microsoft Foundry](https://learn.microsoft.com/en-us/azure/foundry/foundry-models/how-to/use-foundry-models-microsoft-decision) | DigitalOcean documents `typesafe-jev-1.13.0`. Upstage exposes Solar Decide and Flash in beta. Foundry serves Microsoft Decision 1.1 at `/providers/microsoft/v1/systemone` after deployment. |
| Separate contract | [Snowflake](https://docs.snowflake.com/en/user-guide/snowflake-cortex/snowflake-decision), [OpenAI](https://developers.openai.com/api/docs/guides/decisions), [Djev](https://djev.dev/), [Hanzo](https://blog.hanzo.ai/2026-10-07-introducing-kai/) | Snowflake Decision is in open preview via `AI_COMPLETE`. OpenAI takes `input` on `/v1/decisions` with `gpt-6-luna`. Invite-only Djev documents a draft `/v1/request`. Hanzo documents direct Kai, but the OpenRouter `hanzo/kai` metadata lookup still returned 404. |

### NER, classification and reranking

| Provider | Fit and remaining check |
|---|---|
| [Knowledgator Extract-it](https://docs.knowledgator.com/docs/api/extract-it/general-entity-extraction/index.html) | Strongest new hosted NER fit. `POST /inference/extract/` accepts custom entity types and returns half-open character spans. Check Unicode indexing, repeated mentions and threshold behavior on `ner/graded-pool`. Record the served revision if available. |
| [Hugging Face Inference](https://huggingface.co/docs/inference-providers/en/tasks/zero-shot-classification) | The documented `facebook/bart-large-mnli` example uses candidate labels. Set `multi_label: false` and validate all returned scores by label. Check actual model availability for the account. |
| [Jina AI](https://jina.ai/reranker/) | `jina-reranker-v3.5` supports multilingual listwise ranking on `/v1/rerank`. Send every option and request every result. Keep derived score softmax separate from model-supplied choice probabilities. |
| [Mixedbread](https://www.mixedbread.com/docs/production/model-lifecycle) | v4 became the default December 8. v3.1-listwise remains active. [Store search](https://www.mixedbread.com/docs/stores/search/rerank) confirms hosted use. Verify arbitrary inline candidates before comparing with the label-as-document benchmark. Hosted base-v2 retirement on January 1 does not retire local weights. |

## Rechecking the findings

- Read hosted deployments under `catalog/models`. Compare exact provider
  endpoint strings with each linked public feed. Preserve `:free`, case and
  version suffixes. For each OpenRouter ID inspect the individual response
  status, returned `data.id`, endpoint tags and pricing. Match ZDR by tag
  and model, and recheck `expiration_date` in the model feed. Lists change.
- A static check of both decision pools found unique labels within each
  item, three to four choices and IDs matching the [portable question-key
  rules](https://openrouter.ai/docs/guides/features/decisions-schema).
  No suite edits are needed to test these contracts. On an authorized run,
  verify the requested model, returned revision, full option coverage, picked
  label probability, refusals, usage and actual route. Account-specific access,
  inference quality, rate limits and browser compatibility remain untested.
- Keep replacements separate from historical deployments. Use the
  [integration checklist](../../AGENTS.md) and append fresh runs only.
