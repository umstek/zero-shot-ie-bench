# @zsib/cloud

The BYOK tryer for the bench's **hosted** deployments: **Vite 8 + React 19**,
one static page, zero backend. You paste **your own** API key for the selected
deployment's provider; the bench adapter (`bench/src/providers`) runs **in
your browser** and sends the request straight to the provider.

**Your key stays in this browser tab** — it is sent only to the provider,
never to us (there is no us: this page is static). Keys live in React state
only: no `localStorage`, no logging, never in the URL. Reloading clears them
by design.

Local runners have their own app: `apps/local` (proxied server-side, no keys).

## Commands

Run from the repo root (Bun workspaces; this app is covered by the `apps/*` glob):

```sh
bun install                       # once, at the repo root
bun run lake                      # build/*.json first — the app reads it at build time
bun run --cwd apps/cloud dev      # http://localhost:5173
bun run --cwd apps/cloud build    # → apps/cloud/dist/
bun run --cwd apps/cloud preview  # serve the built dist/
bun run --cwd apps/cloud typecheck
```

## Data expectations

Same mechanism as `apps/board`: the app fetches `./data/*.json` at runtime.

- **dev**: a Vite middleware in `vite.config.ts` serves `../../build/**` under
  `/data/**`.
- **build**: `vite build` copies the `build/**` JSON tree into `dist/data/`
  via the same plugin's `closeBundle` hook.

| File                     | Used by                                                             |
| ------------------------ | ------------------------------------------------------------------- |
| `build/deployments.json` | the deployment picker (hosted rows: adapter, endpoint, pinned slug) |
| `build/providers.json`   | per-provider `base_url` + the env var **names** the adapter reads   |

The static files contain credential names only. At request time the browser
sends your key directly to the provider. See the [hosted provider guide](../../docs/hosted-providers.md)
for deployment IDs, retention settings and CLI examples.

## Selecting a route

Use `/try/?deployment=clairic.openrouter` to open the typed field editor.
It takes one field and type per line, such as `invoice_number text`.
Choice and ranking requests take one label per line.

The picker excludes CLI-only providers, fixed-label detectors, incompatible
tracks, unavailable listings and retired deployments. A known failed
preflight replaces the key form with a CLI example. Check the dated
measurements in [browser.ts](../../packages/lake/src/browser.ts) before
enabling another host. Passing OPTIONS does not verify an API key or model.

## Notes

- Both the CLI and this app use the same adapters via
  `@zsib/bench/providers`. Keep that public entry point browser-safe.
  Run `bun scripts/smoke-tryer.ts` after `bun run build:site`.
- Wire-model rule (same as `bench/src/cli.ts`): a URL endpoint selects by the
  pinned `api_slug` from the catalog; a slug endpoint **is** the wire model.
- Deploy target: any static host / Cloudflare Pages (`base: "./"`, relative —
  no router, so no SPA fallback needed).
- Typecheck: `bun run --cwd apps/cloud typecheck`. Lint: covered by the root
  `bun run lint`.
