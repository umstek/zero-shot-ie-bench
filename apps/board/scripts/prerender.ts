// Build-time prerenderer: renders every route to static HTML so crawlers see
// real content (the board's stated purpose is an SEO-friendly static app).
// Runs after `vite build` — reads dist/index.html as the shell, renders each
// route with react-dom/static over a memory-history router, and writes
// dist/<path>/index.html. Every route is
// rendered here, so any other address is a real 404. The browser entry hydrates the same markup.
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
const { createAppRouter } = await import("../src/router");
const { pageMeta, structuredData } = await import("../src/lib/seo");
const { boardData } = await import("../src/queries/data");
const { JOBS } = await import("../src/lib/jobs");

const data = await boardData();
const modelIds = [...new Set(data.deployments.map((d) => d.model_id))].sort();

const shell = await Bun.file(join(distDir, "index.html")).text();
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

// $ in replacement strings is a pattern — always replace through functions.
function renderPage(path: string, html: string): string {
  const meta = pageMeta(path, data);
  const url = canonicalUrlFor(path);
  const image = `${siteOrigin}/og.png`;
  const property = (name: string, content: string) =>
    `<meta property="${name}" content="${escapeAttr(content)}" />`;
  const named = (name: string, content: string) =>
    `<meta name="${name}" content="${escapeAttr(content)}" />`;
  const head = [
    ...(meta.noindex
      ? [named("robots", "noindex")]
      : [`<link rel="canonical" href="${escapeAttr(url)}" />`]),
    // build-site.ts reads this one for the sitemap
    ...(meta.modified ? [named("last-modified", meta.modified)] : []),
    property("og:type", "website"),
    property("og:site_name", "zsib"),
    property("og:title", meta.title.replace(/ \| zsib$/, "")),
    property("og:description", meta.description),
    property("og:url", url),
    property("og:image", image),
    property("og:image:width", "1200"),
    property("og:image:height", "630"),
    property("og:image:alt", "zsib: which AI model should you use?"),
    named("twitter:card", "summary_large_image"),
    ...structuredData(path, meta, siteOrigin).map(
      (d) =>
        `<script type="application/ld+json">${JSON.stringify(d).replaceAll("<", "\\u003c")}</script>`,
    ),
  ];
  return shell
    .replace(/<title>[^<]*<\/title>/, () => `<title>${escapeAttr(meta.title)}</title>`)
    .replace(
      /<meta\s+name="description"\s+content="[^"]*"/,
      () => `<meta name="description" content="${escapeAttr(meta.description)}"`,
    )
    .replace(/<\/head>/i, () => `  ${head.join("\n    ")}\n  </head>`)
    .replace(
      /<div id="root"><\/div>/,
      () => `<div id="root"${path === "/404" ? " data-fresh" : ""}>${html}</div>`,
    );
}

const routes = [
  "/",
  ...JOBS.map((j) => `/results/${j.id}`),
  "/questions",
  "/about",
  "/v1",
  "/v1/explore",
  "/v1/compare",
  "/v1/ner",
  ...modelIds.map((m) => `/model/${m}`),
  "/404",
];

let rendered = 0;
for (const path of routes) {
  const router = createAppRouter(
    createMemoryHistory({ initialEntries: [path === "/" ? path : `${path}/`] }),
  );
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

  // the host serves 404.html, with status 404, for every address without a page
  const out =
    path === "/404" ? resolve(distDir, "404.html") : resolve(distDir, `.${path}`, "index.html");
  await mkdir(dirname(out), { recursive: true });
  await writeFile(out, renderPage(path, html));
  rendered += 1;
}

console.log(`[board] prerendered ${rendered} route(s) into dist`);
