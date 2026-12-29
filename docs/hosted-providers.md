# Hosted providers

Use the [Explorer](https://zsib.umstek.com/explore) to find a deployment
ID. Each row represents a particular host and model version. Look up the
provider in [the registry](../catalog/providers) for its API documentation,
credential names and retention caveats. The [December audit](research/2026-12-26-hosted-provider-audit.md)
links the vendor sources behind this update.

## Run a benchmark

From the repository root, install dependencies with `bun install`. Export
the variables for your chosen provider in the shell or use an ignored
root `.env` file. The following examples submit the entire named pool to
the vendor and may incur charges. Pick only the commands you want to run.

```sh
bun bench/src/cli.ts run --deployment subq-snap-1.3.openrouter --suite decision/mixed-pool
bun bench/src/cli.ts run --deployment subq-snap-1.3.openrouter --suite decision/multilingual-pool
bun bench/src/cli.ts run --deployment extract-it.knowledgator --suite ner/graded-pool
bun run render
```

The CLI checks availability, track compatibility and credentials before
making requests. Each run appends item records and metadata under `runs/`.
Check the recorded endpoint, served revision where available, parameters
and item errors before comparing hosts. Commit new runs with the rendered
README. See [methodology](methodology.md) for scoring and cost conventions.

## Credentials

The examples below use deployment IDs. Set every variable listed for a
route. Account access, region, preview enrollment and billing can affect
whether the model serves a request.

| Provider | Example deployment | Environment variables |
|---|---|---|
| OpenRouter | `subq-snap-1.3.openrouter` | `OPENROUTER_API_KEY` |
| Subquadratic | `subq-snap-1.3.subquadratic` | `SUBQ_API_KEY` |
| Modaic | `mo-2.1.modaic` | `MODAIC_API_KEY` |
| Vercel AI Gateway | `laya.vercel` | `AI_GATEWAY_API_KEY` |
| TypeSafe | `jev.typesafe` | `TYPESAFE_API_KEY` |
| DigitalOcean | `jev.digitalocean` | `DIGITALOCEAN_MODEL_ACCESS_KEY` |
| Upstage | `solar-decide.upstage` | `UPSTAGE_API_KEY` |
| meraGPT | `decider-1.1.meragpt` | `MERAGPT_API_KEY` |
| Bespoke Labs | `nimble-v4.1-max.bespoke` | `BESPOKE_API_KEY` |
| Hanzo | `kai.hanzo` | `HANZO_API_KEY` |
| Maisa Djev | `djev.djev` | `DJEV_API_KEY` |
| OpenAI | `gpt-6-luna-decisions.openai` | `OPENAI_API_KEY` |
| TypeLLM | `typellm-thinking.generate` | `TYPELLM_API_KEY` |
| Fastino | `gliner2-multi-large-v1.fastino` | `FASTINO_API_KEY` |
| Knowledgator | `extract-it.knowledgator` | `KNOWLEDGATOR_API_KEY` |
| Hugging Face Inference | `bart-large-mnli.huggingface` | `HF_TOKEN` |
| Cohere | `rerank-5-pro.cohere` | `COHERE_API_KEY` |
| Voyage AI | `rerank-3.voyageai` | `VOYAGE_API_KEY` |
| Jina AI | `jina-reranker-v3.5.jina` | `JINA_API_KEY` |
| Mixedbread | `mxbai-rerank-v4.mixedbread` | `MXBAI_API_KEY` |
| Cloudflare Workers AI | `clef.workers-ai` | `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_AUTH_TOKEN` |
| Alibaba Cloud Model Studio | `decision-model.bailian` | `DASHSCOPE_API_KEY`, `DASHSCOPE_WORKSPACE_ID`, `DASHSCOPE_REGION` |
| Microsoft Foundry | `microsoft-decision-1.1.foundry` | `AZURE_FOUNDRY_API_KEY`, `AZURE_FOUNDRY_RESOURCE`, `AZURE_DECISION_DEPLOYMENT` |
| Snowflake | `snowflake-decision.snowflake` | `SNOWFLAKE_ACCOUNT`, `SNOWFLAKE_PAT`, `SNOWFLAKE_WAREHOUSE` |

Use a bare workspace ID and one of `ap-southeast-1`, `cn-beijing` or
`us-east-1` for DashScope. Foundry expects the resource name and the
name of your deployed Microsoft Decision model. Snowflake expects an
`org-account` identifier, a programmatic access token and a warehouse
with access to Cortex. The adapter submits a bound prompt to
`AI_COMPLETE` and polls pending statements on the same account.

## Browser playground

[Try a choice](https://zsib.umstek.com/try/?deployment=subq-snap-1.3.openrouter)
with one label per line, or [try typed extraction](https://zsib.umstek.com/try/?deployment=clairic.openrouter).
For the text “Invoice number INV-594. Total 20 USD.” enter the following
fields, one per line.

```text
invoice_number text
total number
```

The editor supports `text`, `number` and `date`. The response preserves
the vendor's field values and any evidence or uncertainty it returns.
OpenRouter uses its alpha extraction endpoint. Workers AI Clairic and
Clairic Flash use a separate adapter. Typed extraction is scored on
`typed-extract/fields-v2`. Use the CLI for span NER.

The playground keeps credentials in tab memory and sends requests directly
to the chosen provider. Reload to clear the keys. Keep server credentials
in the CLI. Providers marked `cli_only` are excluded from the browser
picker. Where a measured browser preflight failed, the picker shows a CLI
command and suppresses the key form. A passing preflight only checks the
browser's permission to attempt the request.

Review retention before entering private data. Fastino requests explicitly
send `store: false`. TypeSafe requires an organization setting. OpenRouter
may offer multiple upstreams for one model and the adapter leaves routing
to the account. Check routing and safety retention exceptions. A catalog
badge describes the recorded route assessment and cannot verify account
settings.

## What was verified in December 2026

- The OpenRouter decision pools exercised Snap 1.3, Jev 1.13 and 1.14,
  Parallel Decisions Fast, raven-1 and ScaleDown Classify-1. Parallel and
  ScaleDown receive the label itself as each option description. Raven
  receives a user message as state. These settings are recorded per run.
  ScaleDown returned HTTP 502 and 504 errors on most multilingual
  requests. Treat its multilingual result as an availability observation.
  This is about version 1. On the v2 sets it answered everything, after
  timed-out requests were sent again.
- OpenRouter returned the expected synthetic invoice number from Clairic,
  Schematron v2 Small and Turbo, and ScaleDown Extract. This was a field
  extraction smoke test. It contributes no leaderboard scores.
- The new direct routes have offline tests of request and response handling.
  Live benchmarks still need each vendor's credentials. TypeLLM thinking
  now requests its budget per question. Historical runs predate that fix.
- The `fastino.chat`, `typellm.generate` and `huggingface.classify` adapters send
  bare labels, without the v2 instructions or label descriptions. Mark such a result "names only" before comparing it on v2.
- Missing provider listings are marked `unavailable` while history remains
  visible. The CLI, picks and playground honor scheduled retirements from
  the start of the recorded UTC date. Verify the endpoint before reactivating
  a route. A paid slug and a `:free` slug can have different lifetimes.
