// The hosted tryer (apps/cloud) loads bench/src/providers in a browser. One
// import there that reaches for Node — or for the lake's main entry, which
// brings the filesystem loader — takes /try/ down before React mounts, while
// typecheck, tests and the build all stay green. CI's post-build smoke test
// (scripts/smoke-tryer.ts) is the last line of defence; these checks are the
// same guard at unit level, so `bun run check` fails on it too:
//   1. walk every runtime import reachable from the tryer's entry and fail on
//      the first module a browser cannot load;
//   2. bundle the providers for a browser and evaluate the bundle in an empty
//      realm — a module that touches Node, or a global a browser lacks, while
//      it loads throws here.
import { describe, expect, test } from "bun:test";
import { existsSync, readFileSync } from "node:fs";
import { isBuiltin } from "node:module";
import { dirname, extname, join, relative, resolve } from "node:path";
import { runInNewContext } from "node:vm";

const repoRoot = join(import.meta.dir, "..", "..");
const tryerEntry = join(repoRoot, "apps", "cloud", "src", "main.tsx");
const providersEntry = join(repoRoot, "bench", "src", "providers", "index.ts");
const sourceExtensions = [".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs"];
const isSource = (path: string) => sourceExtensions.includes(extname(path));
const show = (path: string) => relative(repoRoot, path).split("\\").join("/");
const isNodeBuiltin = (specifier: string) => specifier.startsWith("node:") || isBuiltin(specifier);

/** The file an import points at when it is one of ours — a relative path, or
 *  a workspace package (`@zsib/<name>` or `@zsib/<name>/<subpath>`) through
 *  its exports map. Null for anything the bundler takes from node_modules
 *  (react, zod, …) and for stylesheets and assets. */
function resolveImport(from: string, specifier: string): string | null {
  if (specifier.startsWith(".")) {
    const base = resolve(dirname(from), specifier);
    const candidates = [
      base,
      ...sourceExtensions.map((ext) => `${base}${ext}`),
      ...sourceExtensions.map((ext) => join(base, `index${ext}`)),
    ];
    return candidates.find((candidate) => existsSync(candidate)) ?? null;
  }
  const match = /^@zsib\/([^/]+)(?:\/(.*))?$/.exec(specifier);
  if (!match) return null;
  const packageDir =
    match[1] === "bench" ? join(repoRoot, "bench") : join(repoRoot, "packages", match[1] ?? "");
  const packageJson = join(packageDir, "package.json");
  if (!existsSync(packageJson)) return null;
  const { exports } = JSON.parse(readFileSync(packageJson, "utf8")) as {
    exports?: Record<string, string>;
  };
  const target = exports?.[match[2] ? `./${match[2]}` : "."];
  return target ? join(packageDir, target) : null;
}

type Edge = { from: string; specifier: string };

/** Every runtime import reachable from `entry`: the files, every edge, and a
 *  `pathTo` that names the chain of imports behind an edge. Type-only imports
 *  never appear — the scanner erases them the way the bundler does. */
function walk(entry: string) {
  const files: string[] = [];
  const edges: Edge[] = [];
  const reachedThrough = new Map<string, Edge>();
  const seen = new Set([entry]);
  const queue = [entry];
  while (queue.length > 0) {
    const file = queue.shift();
    if (file === undefined) break;
    files.push(file);
    const extension = extname(file);
    const loader = extension === ".tsx" || extension === ".jsx" ? "tsx" : "ts";
    const imports = new Bun.Transpiler({ loader }).scanImports(readFileSync(file, "utf8"));
    for (const { path: specifier } of imports) {
      const edge = { from: file, specifier };
      edges.push(edge);
      if (isNodeBuiltin(specifier)) continue;
      const target = resolveImport(file, specifier);
      if (target && isSource(target) && !seen.has(target)) {
        seen.add(target);
        reachedThrough.set(target, edge);
        queue.push(target);
      }
    }
  }
  const pathTo = (edge: Edge): string => {
    const links = [`"${edge.specifier}" (from ${show(edge.from)})`];
    let importer = edge.from;
    while (reachedThrough.has(importer)) {
      const via = reachedThrough.get(importer);
      if (via === undefined) break;
      links.unshift(`"${via.specifier}" (from ${show(via.from)})`);
      importer = via.from;
    }
    return links.join("\n    → ");
  };
  return { files, edges, pathTo };
}

describe("the hosted tryer's import graph", () => {
  const graph = walk(tryerEntry);
  const reached = graph.files.map(show);

  test("is walked through the providers, so the checks below cover them", () => {
    expect(reached).toContain("bench/src/providers/index.ts");
    expect(reached).toContain("bench/src/providers/systemone.ts");
    // the pure calibration module is in the graph …
    expect(reached).toContain("packages/lake/src/calibration.ts");
  });

  test("imports no Node builtin", () => {
    const offenders = graph.edges.filter((edge) => isNodeBuiltin(edge.specifier));
    expect(offenders.map(graph.pathTo)).toEqual([]);
  });

  test("reads nothing of import.meta that only Node and Bun provide", () => {
    const readers = graph.files.filter((file) =>
      /\bimport\.meta\.(dir|path|main|require)\b/.test(readFileSync(file, "utf8")),
    );
    expect(readers.map(show)).toEqual([]);
  });
});

describe("the providers bundled for a browser", () => {
  test("start in an empty realm", async () => {
    const result = await Bun.build({
      entrypoints: [providersEntry],
      target: "browser",
      format: "iife",
    });
    expect(result.success).toBe(true);
    const bundle = result.outputs[0];
    if (!bundle) throw new Error("bun build returned no output");
    const code = await bundle.text();
    expect(() => runInNewContext(code, {}, { filename: "providers.js" })).not.toThrow();
  });
});
