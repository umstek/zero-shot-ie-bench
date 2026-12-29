# Adding a model

The recipe (docs/plan/03 rule 1–2). Code changes only when a
new API *contract* or a new dependency island arrives.

## 1. Catalog entry

One YAML file: `catalog/models/<org>/<model>.yaml` — id, family, org,
license, claims, versions, deployments (hosted: provider + endpoint +
adapter; local: runner island + runtime + requires).
`bun run validate` gates the shape. Adding a hosted model touches code
only if its provider speaks a new contract — then one adapter file in
`bench/src/providers/` and a registry line. A local model is one module
in an existing island; a new island only when its pins conflict with
every existing one.

### Hosted deployment checklist

- Reuse the model file across hosts. Append versions for new slugs and
  keep the old versions referenced by runs. Add provider metadata in
  `catalog/providers/` with contract names, docs, base URL, retention
  evidence and environment variable **names**. Use `cli_only: true` for
  server credentials or account-specific setup.
- Record request variants in deployment `params`. Supported keys are
  `conversation`, `label_descriptions`, `choice_as_noul`, `thinking` and `thinking_budget`.
  Flag fixed-label models with `claims.capabilities.custom_labels: false`.
  Use deployment `status: unavailable` for a missing route and
  `expires_on: YYYY-MM-DD` for a confirmed sunset. Keep history intact.
- Expose new adapters through `@zsib/bench/providers` and keep its import
  graph browser-safe. Test with injected fetch responses, including
  malformed results. Measure browser preflights on the actual POST path
  and record the date in `packages/lake/src/browser.ts`.
- Update the [provider guide](hosted-providers.md), README coverage,
  board overview and changelog. Check the CLI and playground select the
  intended version, credentials and options. Run `NODE_ENV=test bun run check`
  and `bun run validate`.

## 2. Bench

`bun run --cwd bench dev run --deployment <id> --suite decision/mixed-pool`
(then the multilingual pool). NER models: `--suite ner/graded-pool`. A local
model needs its island runner first: `uv run uvicorn <pkg>.server:app
--port …`, `ZSIB_RUNNER_<ISLAND>=http://127.0.0.1:<port>`. Without a runner
URL the bench writes a `deferred` run — that is correct, not a failure. The
run lands in `runs/`, the lake picks it up, `bun run render` regenerates the
README tables, and CI's `render && git diff --exit-code` keeps every
human-facing number generated. Commit `runs/` and the README together.
