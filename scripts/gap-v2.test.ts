import { expect, test } from "bun:test";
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
