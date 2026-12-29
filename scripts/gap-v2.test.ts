import { afterAll, expect, test } from "bun:test";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const run = (...args: string[]) => {
  const p = Bun.spawnSync(["bun", join(import.meta.dir, "gap-v2.ts"), ...args], {
    env: { ...process.env, OPENROUTER_API_KEY: "" },
  });
  return { code: p.exitCode, out: p.stdout.toString(), err: p.stderr.toString() };
};
const base = ["--provider", "openrouter", "--out", "/nonexistent/gap.jsonl"];

test("plans by default without a key or a request", () => {
  const { code, out } = run(...base);
  expect(code).toBe(0);
  expect(out).toMatch(/^\d+ of \d+ active deployments, \d+ requests, estimate \$/);
});

test("refuses to send without a cap, without a key, or for span pools", () => {
  expect(run(...base, "--send").err).toContain("--send needs --max-usd");
  expect(run(...base, "--send", "--max-usd", "1").err).toContain("Missing OPENROUTER_API_KEY");
  expect(run(...base, "--pools", "spans").err).toContain("choice pools only");
});

const tmp = mkdtempSync(join(tmpdir(), "gap-v2-"));
afterAll(() => rmSync(tmp, { recursive: true, force: true }));

// Runs the real script with every request answered by `reply` inside the process.
function send(name: string, reply: string, ...args: string[]) {
  const stub = join(tmp, `${name}.ts`);
  writeFileSync(
    stub,
    `let calls = 0;
globalThis.fetch = (async (_url: string, init: RequestInit) => {
  const { questions } = JSON.parse(String(init.body));
  const id = Object.keys(questions ?? {})[0] ?? "";
  const options = Object.keys(questions?.[id]?.criteria ?? {});
  calls++;
  ${reply}
}) as unknown as typeof fetch;
`,
  );
  // a missing parent directory must not cost an answer
  const out = join(tmp, name, "new", "gap.jsonl");
  const p = Bun.spawnSync(
    ["bun", "--preload", stub, join(import.meta.dir, "gap-v2.ts")].concat(
      ["--provider", "openrouter", "--pools", "hard-reworded", "--described", "--out", out],
      ["--send", "--max-usd", "1", ...args],
    ),
    { env: { ...process.env, OPENROUTER_API_KEY: "test" } },
  );
  const lines = readFileSync(out, "utf8").split("\n").filter(Boolean);
  return { out, text: p.stdout.toString(), rows: lines.map((l) => JSON.parse(l)) };
}

const ANSWER = `
  const probabilities = Object.fromEntries(options.map((o, i) => [o, [0.6, 0.3, 0.1][i]]));
  const answers = { [id]: { type: "choice", choice: options[0], probabilities } };
  return Response.json({ model: "m", answers, usage: { cost: 0.00001 } });`;

test("keeps the full label distribution and resumes only the same request", () => {
  const first = send("answers", ANSWER);
  const row = first.rows.find((r) => r.probs);
  expect(Object.values(row.probs)).toEqual([0.6, 0.3, 0.1]);
  expect(row.prob).toBe(0.6);
  const same = send("answers", ANSWER);
  const again = (id: string, rows: { deployment: string }[]) =>
    rows.filter((r) => r.deployment === id).length;
  expect(again(row.deployment, same.rows)).toBe(1);
  const older = same.rows.map((r) =>
    r.deployment === row.deployment ? { ...r, model_version: "older" } : r,
  );
  writeFileSync(first.out, older.map((r) => `${JSON.stringify(r)}\n`).join(""));
  expect(again(row.deployment, send("answers", ANSWER).rows)).toBe(2);
}, 30_000);

test("leaves an item for later when the provider asks for a long wait", () => {
  const { text, rows } = send(
    "wait",
    `return new Response("{}", { status: 429, headers: { "retry-after": "600" } });`,
  );
  expect(text).toContain("asked to wait 600 s, left for later");
  expect(rows).toEqual([]);
}, 30_000);
