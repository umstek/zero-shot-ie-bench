# Static Hosting (Cloudflare)

The benchmark board (`apps/board`) and browser BYOK tryer (`apps/cloud`) are built and served together as a single static site via Cloudflare Workers Static Assets and [Alchemy](../alchemy.run.ts).

## Domains and Routing

- **Production:** `https://zsib.umstek.com` (Worker `zsib`)
  - `/` (current results, plus `/questions`, `/about`, `/v1`, `/v1/explore`, `/v1/compare`, `/v1/ner`, `/model/*`; `_redirects` sends the old version 1 addresses there) → `apps/board`
  - `/try/` → `apps/cloud`
- **Staging:** `https://zsib.staging.umstek.com` (Worker `zsib-staging`, same unified layout)
- **301 Redirect aliases** → `https://zsib.umstek.com` (preserving path and query string):
  - `zero-shot-ie-bench.umstek.com`
  - `zsieb.umstek.com`
  - `ie-bench.umstek.com`
  - `iebench.umstek.com`

## Build and Asset Configuration

- **Build command:** `bun install && bun run build:site`
- **Output directory:** `dist-site`
- **Cloudflare config:** [`alchemy.run.ts`](../alchemy.run.ts) (`assets.htmlHandling: "auto-trailing-slash"`, `assets.notFoundHandling: "404-page"`: every page is prerendered, so an unknown address gets `404.html`, stage-specific Worker name and custom domain).

`bun run build:site` builds the data lake (`bun run lake`), builds and prerenders `apps/board`, builds `apps/cloud`, and runs `scripts/build-site.ts` to assemble `dist-site/` along with `_headers`, `robots.txt`, and `sitemap.xml` (using `SITE_ORIGIN`, defaulting to `https://zsib.umstek.com`).

When `SITE_ORIGIN` is anything other than `https://zsib.umstek.com` (such as staging), `scripts/build-site.ts` automatically emits `Disallow: /` in `robots.txt` and `X-Robots-Tag: noindex, nofollow` in `_headers`.

The board links to the playground under `/try/?deployment=<id>`. Serve
both apps from the same build so deployment IDs and provider metadata
match. API credentials for hosted models are supplied by the visitor
and do not belong in the static build or deployment environment.

## Deployment with GitHub Actions and Alchemy

- **Staging (`zsib-staging`, `https://zsib.staging.umstek.com`):** deployed automatically on every push to `main` (or manual `workflow_dispatch`) by [`.github/workflows/deploy-staging.yml`](../.github/workflows/deploy-staging.yml) (`SITE_ORIGIN=https://zsib.staging.umstek.com`, `bunx alchemy deploy --stage staging --yes --adopt --no-input`, auto `Disallow: /` + `X-Robots-Tag: noindex, nofollow`).
- **Production (`zsib`, `https://zsib.umstek.com`):** deployed automatically when a GitHub Release is published (or manual `workflow_dispatch`) by [`.github/workflows/deploy.yml`](../.github/workflows/deploy.yml) (`bunx alchemy deploy --stage production --yes --adopt --no-input`).
- **Required GitHub repository secrets:**
  - `CLOUDFLARE_API_TOKEN` (Workers Scripts Edit + Zone/DNS/Workers Routes permissions on `umstek.com` for custom domain attachment)
  - `CLOUDFLARE_ACCOUNT_ID`

## Cloudflare Redirect Rule

Ensure the 4 alias hostnames have **Proxied** DNS records in the `umstek.com` zone (for example, `AAAA` `100::` with Proxied enabled) so Cloudflare receives requests for them, then configure a Single Redirect Rule in the `umstek.com` zone to forward all alias hostnames to the canonical domain:

- **Filter expression:**
  ```text
  (http.host in {"zero-shot-ie-bench.umstek.com" "zsieb.umstek.com" "ie-bench.umstek.com" "iebench.umstek.com"})
  ```
- **Target URL (Dynamic expression):**
  ```text
  concat("https://zsib.umstek.com", http.request.uri.path)
  ```
- **Status code:** `301`
- **Preserve query string:** Enabled
