// Static, dated browser-CORS verdicts for the BYOK tryer (apps/cloud): its
// adapters run client-side, so a provider is only usable there if its API
// answers the CORS preflight with Access-Control-Allow-Origin. Measured by
// hand with a credential-free OPTIONS (no key sent, none printed):
//   curl -s -i -X OPTIONS "<endpoint>" \
//     -H "Origin: https://example.pages.dev" \
//     -H "Access-Control-Request-Method: POST" \
//     -H "Access-Control-Request-Headers: authorization, content-type"
// The endpoints are the real POST paths the bench adapters call
// (bench/src/providers/*), not the provider root. Remeasure when a provider
// changes its CORS posture and bump the dates.
export type BrowserCors = {
  /** whether the provider lets a browser call it (preflight answered) */
  ok: boolean;
  /** dated preflight measurement detail */
  note: string;
};

export const BROWSER_CORS: Record<string, BrowserCors> = {
  ...Object.fromEntries(
    ["modaic", "subquadratic", "vercel", "jina", "upstage", "hanzo", "huggingface"].map((id) => [
      id,
      {
        ok: true,
        note: "POST preflight allowed Authorization and Content-Type from the production board on 2026-12-27.",
      },
    ]),
  ),
  ...Object.fromEntries(
    ["mixedbread", "meragpt"].map((id) => [
      id,
      { ok: false, note: "No Access-Control-Allow-Origin on 2026-12-27. Use the CLI." },
    ]),
  ),
  digitalocean: {
    ok: false,
    note: "Wildcard headers do not allow Authorization in a browser (2026-12-27).",
  },
  openrouter: {
    ok: true,
    note:
      "Preflights measured on 2026-11-11 (systemone, rerank) and 2026-12-27 (decisions, extractions): " +
      "HTTP 204, Access-Control-Allow-Origin: * — works in browser",
  },
  typellm: {
    ok: false,
    note:
      "preflight OPTIONS measured 2026-11-11 (POST /v1/generate): HTTP 401 with no CORS " +
      "headers — the browser blocks the call",
  },
  fastino: {
    ok: false,
    note:
      "preflight OPTIONS measured 2026-11-11 (POST /v1/systemone and /v1/chat/completions): " +
      "HTTP 400 with allow-methods/allow-headers but no Access-Control-Allow-Origin " +
      "(origin-gated) — the preflight fails",
  },
  typesafe: {
    ok: false,
    note:
      "preflight OPTIONS measured 2026-11-11 (POST /v1/systemone): HTTP 400 with allow-" +
      "methods/allow-headers but no Access-Control-Allow-Origin (origin-gated) — the " +
      "preflight fails",
  },
  "cloudflare-workers-ai": {
    ok: false,
    note:
      "preflight OPTIONS measured 2026-11-11 (POST /accounts/<account>/ai/run/<model>): " +
      "HTTP 405 Method Not Allowed with no CORS headers — the browser blocks the call",
  },
};
