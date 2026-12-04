// Smoke test for the hosted tryer's built bundle (dist-site/try). The page's
// script is evaluated the way a browser loads it — one pass through a fresh
// realm with no Node globals, against a stub DOM. A module that reaches for
// Node while it loads (a filesystem loader, a path join) throws here before
// React mounts; that is how one browser-unsafe import once took the whole
// /try/ page down while typecheck, tests and the build all stayed green.
// Run after `bun run build:site`.
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { runInNewContext } from "node:vm";

const assetsDir = join(import.meta.dir, "..", "dist-site", "try", "assets");
const bundles = readdirSync(assetsDir).filter((name) => name.endsWith(".js"));
if (bundles.length !== 1) {
  throw new Error(`expected one tryer bundle under dist-site/try/assets, found ${bundles.length}`);
}
let code = readFileSync(join(assetsDir, bundles[0] ?? ""), "utf8");
if (/^\s*(?:import|export)\s/m.test(code)) {
  throw new Error(
    "the tryer bundle now has static import/export statements; this smoke test evaluates a single classic script",
  );
}
// a module read as a classic script has no import.meta: hand it the one a
// browser would
code = code.replaceAll("import.meta", '({ url: "http://try.local/assets/" })');

/** A universal stand-in: every property is another stub, calling it returns a
 *  stub, `new` returns a stub, and nothing is ever `in` it. React only needs
 *  a container whose nodeType says "element". */
function stub(overrides: Record<string | symbol, unknown> = {}): object {
  function target() {}
  return new Proxy(target, {
    get(_target, key) {
      if (key in overrides) return overrides[key];
      if (key === Symbol.toPrimitive) return () => "";
      if (key === "then") return undefined; // never thenable
      return stub();
    },
    apply: () => stub(),
    construct: () => stub(),
    set: () => true,
    has: () => false,
  });
}

const document = stub({
  nodeType: 9,
  getElementById: () => stub({ nodeType: 1 }),
});
try {
  runInNewContext(
    code,
    {
      window: stub(),
      document,
      navigator: stub({ userAgent: "zsib-tryer-smoke" }),
      location: stub({ href: "http://try.local/try/" }),
      performance: { now: () => 0 },
      // no rendering work runs: React schedules through the first of these it
      // finds, and each is a no-op
      setImmediate: () => 0,
      setTimeout: () => 0,
      setInterval: () => 0,
      requestAnimationFrame: () => 0,
      console,
    },
    { filename: "tryer-bundle.js" },
  );
} catch (error) {
  console.error("tryer bundle failed to start", error);
  process.exit(1);
}
console.log("tryer bundle starts without Node");
