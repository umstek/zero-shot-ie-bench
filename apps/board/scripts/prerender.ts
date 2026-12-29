// Build-time prerenderer: renders every route to static HTML so crawlers see
// real content (the board's stated purpose is an SEO-friendly static app).
// Runs after `vite build` — reads dist/index.html as the shell, renders each
// route with react-dom/static over a memory-history router, and writes
// dist/<path>/index.html. dist/index.html stays as the SPA fallback for any
// path not prerendered. The browser entry hydrates the same markup.
//
// Run from apps/board: `bun scripts/prerender.ts` (wired into `npm run build`).

import { mkdir, writeFile } from "node:fs/promises";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { createMemoryHistory, RouterProvider } from "@tanstack/react-router";
import { createElement } from "react";
import { prerender } from "react-dom/static";

const here = dirname(fileURLToPath(import.meta.url));
const distDir = resolve(here, "../dist");

// The board fetches lake JSON with root-relative URLs (/data/...); resolve
// those against the built dist tree so the server render sees real data.
const realFetch = globalThis.fetch;
globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
  const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
  if (url.startsWith("/data/")) {
    const file = join(distDir, ...url.replaceAll("\\", "/").split("/").filter(Boolean));
    return new Response(await Bun.file(file), { headers: { "content-type": "application/json" } });
  }
  return realFetch(input, init);
}) as typeof fetch;

// Import after the fetch patch: module code may capture references eagerly.
const { createAppRouter, ROUTE_META } = await import("../src/router");
const { JOBS } = await import("../src/lib/jobs");

type Deployment = { model_id: string; display: string };
const deployments: Deployment[] = await Bun.file(join(distDir, "data/deployments.json")).json();
const modelIds = [...new Set(deployments.map((d) => d.model_id))].sort();
const displayOf = new Map<string, string>();
for (const d of deployments) {
  displayOf.set(d.model_id, displayOf.has(d.model_id) ? d.model_id : (d.display ?? d.model_id));
}

const shell = await Bun.file(join(distDir, "index.html")).text();
const fallbackDescription =
  shell.match(/<meta\s+name="description"\s+content="([^"]*)"/)?.[1] ?? "";
const siteOrigin = (process.env.SITE_ORIGIN?.trim() || "https://zsib.umstek.com").replace(
  /\/+$/,
  "",
);

function canonicalUrlFor(path: string): string {
  const cleanPath = path === "/" ? "/" : `/${path.replace(/^\/+|\/+$/g, "")}/`;
  return `${siteOrigin}${cleanPath}`;
}

function escapeAttr(value: string): string {
  return value
    .replaceAll("&", "&amp;")
    .replaceAll('"', "&quot;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

function metaFor(path: string): { title: string; description: string } {
  if (path.startsWith("/model/")) {
    const display = displayOf.get(path.slice("/model/".length)) ?? path;
    return {
      title: `${display} — zsib board`,
      description: `Benchmark runs for ${display}: accuracy, latency and measured price across the decision and NER pools.`,
    };
  }
  return ROUTE_META[path] ?? { title: "zsib — decision board", description: fallbackDescription };
}

// $ in replacement strings is a pattern — always replace through functions.
function renderPage(path: string, html: string): string {
  const meta = metaFor(path);
  const canonicalTag = `<link rel="canonical" href="${escapeAttr(canonicalUrlFor(path))}" />`;
  const withCanonical = /<link\s+rel="canonical"[^>]*>/i.test(shell)
    ? shell.replace(/<link\s+rel="canonical"[^>]*>/i, () => canonicalTag)
    : shell.replace(/<\/head>/i, () => `  ${canonicalTag}\n  </head>`);
  return withCanonical
    .replace(/<title>[^<]*<\/title>/, () => `<title>${meta.title}</title>`)
    .replace(
      /<meta\s+name="description"\s+content="[^"]*"/,
      () => `<meta name="description" content="${meta.description}"`,
    )
    .replace(/<div id="root"><\/div>/, () => `<div id="root">${html}</div>`);
}

const routes = [
  "/",
  "/results",
  ...JOBS.map((j) => `/results/${j.id}`),
  "/questions",
  "/about",
  "/v1",
  "/v1/explore",
  "/v1/compare",
  "/v1/ner",
  ...modelIds.map((m) => `/model/${m}`),
];

let rendered = 0;
for (const path of routes) {
  const router = createAppRouter(createMemoryHistory({ initialEntries: [path] }));
  await router.load(); // resolve matches before rendering, like the SSR docs
  // Finished HTML, with nothing left to stream: streaming leaves scripts inside #root,
  // which the browser's first render then does not match.
  const { prelude } = await prerender(createElement(RouterProvider, { router }), {
    progressiveChunkSize: Number.POSITIVE_INFINITY,
  });
  const html = await new Response(prelude).text();
  if (html.length < 500 || html.includes("Switched to client rendering")) {
    throw new Error(`prerender: ${path} rendered badly (${html.length} bytes) — see errors above`);
  }

  const out = resolve(distDir, `.${path}`, "index.html");
  await mkdir(dirname(out), { recursive: true });
  await writeFile(out, renderPage(path, html));
  rendered += 1;
}

console.log(`[board] prerendered ${rendered} route(s) into dist`);
