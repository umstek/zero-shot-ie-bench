// Assemble the unified static Cloudflare site into dist-site/:
//   /       -> apps/board/dist/**
//   /try/   -> apps/cloud/dist/**
// Plus Cloudflare _headers, robots.txt, and a dynamically discovered sitemap.xml.
import { existsSync, statSync } from "node:fs";
import { cp, mkdir, readdir, readFile, rm, writeFile } from "node:fs/promises";
import { dirname, join, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";

export const DEFAULT_SITE_ORIGIN = "https://zsib.umstek.com";

const CRITICAL_OUTPUT_FILES = [
  "index.html",
  "try/index.html",
  "try/data/deployments.json",
  "data/deployments.json",
  "_headers",
  "_redirects",
  "robots.txt",
  "sitemap.xml",
] as const;

const HEADERS_CONTENT = [
  "/assets/*",
  "  Cache-Control: public, max-age=31536000, immutable",
  "",
  "/try/assets/*",
  "  Cache-Control: public, max-age=31536000, immutable",
  "",
  "/",
  "  Cache-Control: public, max-age=0, must-revalidate",
  "",
  "/index.html",
  "  Cache-Control: public, max-age=0, must-revalidate",
  "",
  "/try/",
  "  Cache-Control: public, max-age=0, must-revalidate",
  "",
  "/try/index.html",
  "  Cache-Control: public, max-age=0, must-revalidate",
  "",
  "/data/*",
  "  Cache-Control: public, max-age=0, must-revalidate",
  "",
  "/try/data/*",
  "  Cache-Control: public, max-age=0, must-revalidate",
  "",
].join("\n");

// Version 1 used to be the whole site. Keep its old addresses working.
const REDIRECTS_CONTENT = Object.entries({
  "/picks": "/v1/",
  "/explore": "/v1/explore/",
  "/compare": "/v1/compare/",
  "/ner": "/v1/ner/",
  "/v2": "/",
  "/results": "/results/text/",
})
  .flatMap(([from, to]) => [`${from} ${to} 301`, `${from}/ ${to} 301`, ""])
  .join("\n");

export interface AssembleSiteOptions {
  boardDist: string;
  cloudDist: string;
  outDir: string;
  siteOrigin?: string;
  allowIndexing?: boolean;
}

export interface AssembleSiteResult {
  outDir: string;
  siteOrigin: string;
  allowIndexing: boolean;
  routes: string[];
}

function normalizeOrigin(origin?: string): string {
  const raw = origin?.trim();
  const base = raw && raw.length > 0 ? raw : DEFAULT_SITE_ORIGIN;
  return base.replace(/\/+$/, "");
}

function escapeXml(value: string): string {
  return value
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&apos;");
}

async function discoverRoutes(rootDir: string, relDir = ""): Promise<string[]> {
  const dir = relDir.length > 0 ? join(rootDir, relDir) : rootDir;
  const routes: string[] = [];
  for (const entry of await readdir(dir, { withFileTypes: true })) {
    if (entry.isDirectory()) {
      const childRel = relDir.length > 0 ? `${relDir}/${entry.name}` : entry.name;
      routes.push(...(await discoverRoutes(rootDir, childRel)));
    } else if (entry.isFile() && entry.name === "index.html") {
      routes.push(relDir.length > 0 ? `/${relDir}/` : "/");
    }
  }
  return relDir.length === 0 ? routes.sort() : routes;
}

function renderHeaders(allowIndexing: boolean): string {
  if (allowIndexing) return HEADERS_CONTENT;
  return `${HEADERS_CONTENT}\n/*\n  X-Robots-Tag: noindex, nofollow\n`;
}

function renderRobotsTxt(siteOrigin: string, allowIndexing: boolean): string {
  if (!allowIndexing) {
    return "User-agent: *\nDisallow: /\n";
  }
  return `User-agent: *\nAllow: /\nSitemap: ${siteOrigin}/sitemap.xml\n`;
}

/** Pages that ask search engines to stay away are not in the sitemap. */
async function sitemapEntries(outDir: string, routes: string[]) {
  const pages = await Promise.all(
    routes.map(async (route) => {
      const html = await readFile(join(outDir, route, "index.html"), "utf8");
      return {
        route,
        hidden: html.includes('<meta name="robots" content="noindex"'),
        modified: html.match(/<meta name="last-modified" content="(\d{4}-\d{2}-\d{2})"/)?.[1],
      };
    }),
  );
  return pages.filter((p) => !p.hidden);
}

function renderSitemapXml(
  siteOrigin: string,
  pages: { route: string; modified?: string }[],
): string {
  const urls = pages.map(
    ({ route, modified }) =>
      `  <url>\n    <loc>${escapeXml(`${siteOrigin}${route}`)}</loc>\n${
        modified ? `    <lastmod>${modified}</lastmod>\n` : ""
      }  </url>`,
  );
  return [
    '<?xml version="1.0" encoding="UTF-8"?>',
    '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">',
    ...urls,
    "</urlset>",
    "",
  ].join("\n");
}

function assertDirExists(dirPath: string, label: string): void {
  if (!existsSync(dirPath) || !statSync(dirPath).isDirectory()) {
    throw new Error(`build-site: missing ${label} directory at ${dirPath}`);
  }
}

function verifyCriticalFiles(outDir: string): void {
  const missing = CRITICAL_OUTPUT_FILES.filter((rel) => {
    const filePath = join(outDir, rel);
    return !existsSync(filePath) || !statSync(filePath).isFile();
  });
  if (missing.length > 0) {
    throw new Error(`build-site: missing critical output file(s): ${missing.join(", ")}`);
  }
}

/** Assemble the unified static site directory from built board and cloud bundles. */
export async function assembleSite(options: AssembleSiteOptions): Promise<AssembleSiteResult> {
  const boardDist = resolve(options.boardDist);
  const cloudDist = resolve(options.cloudDist);
  const outDir = resolve(options.outDir);
  const siteOrigin = normalizeOrigin(options.siteOrigin);
  const allowIndexing = options.allowIndexing ?? siteOrigin === DEFAULT_SITE_ORIGIN;

  assertDirExists(boardDist, "boardDist");
  assertDirExists(cloudDist, "cloudDist");

  await rm(outDir, { recursive: true, force: true });
  await mkdir(outDir, { recursive: true });

  await cp(boardDist, outDir, { recursive: true });
  await cp(cloudDist, join(outDir, "try"), { recursive: true });

  await writeFile(join(outDir, "_headers"), renderHeaders(allowIndexing), "utf8");
  await writeFile(join(outDir, "_redirects"), REDIRECTS_CONTENT, "utf8");
  await writeFile(join(outDir, "robots.txt"), renderRobotsTxt(siteOrigin, allowIndexing), "utf8");

  const routes = await discoverRoutes(outDir);
  const pages = await sitemapEntries(outDir, routes);
  await writeFile(join(outDir, "sitemap.xml"), renderSitemapXml(siteOrigin, pages), "utf8");

  verifyCriticalFiles(outDir);
  return { outDir, siteOrigin, allowIndexing, routes };
}

if (import.meta.main) {
  const repoRoot = resolve(dirname(fileURLToPath(import.meta.url)), "..");
  const result = await assembleSite({
    boardDist: join(repoRoot, "apps", "board", "dist"),
    cloudDist: join(repoRoot, "apps", "cloud", "dist"),
    outDir: join(repoRoot, "dist-site"),
    siteOrigin: process.env.SITE_ORIGIN,
  });
  const displayDir = relative(repoRoot, result.outDir) || ".";
  const indexingTag = result.allowIndexing ? "" : " (noindex)";
  console.log(
    `[site] assembled ${displayDir} (${result.routes.length} routes, origin ${result.siteOrigin})${indexingTag}`,
  );
}
