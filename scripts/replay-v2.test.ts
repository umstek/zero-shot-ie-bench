import { afterAll, expect, test } from "bun:test";
import { mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { LoadedRun } from "../packages/lake/src/load";
import { loadSuite } from "../packages/lake/src/suite";
import { RunItem, RunMeta } from "../packages/schema/src/run";
import { freeze, type Pool } from "./freeze-v2";
import { checkDrafts, review } from "./plan-v2";
import { parseArgs, replay, sameRequest } from "./replay-v2";

const tmp = mkdtempSync(join(tmpdir(), "replay-v2-"));
afterAll(() => rmSync(tmp, { recursive: true, force: true }));

// Synthetic in-memory runs that answer every source item with its v1 gold.
function fakeRun(source: string): LoadedRun {
  const suite = loadSuite(source);
  return {
    meta: RunMeta.parse({
      run_id: `fake-${source}`,
      status: "ok",
      deferred_reason: null,
      deployment: "test/deployment",
      model_version: "test@1",
      served_version: "test@1",
      where: { kind: "hosted", provider: "test" },
      suite: source,
      suite_version: suite.meta.version,
      suite_hash: suite.hash,
      params: {},
      params_hash: null,
      bench: { version: "0", git_sha: "0" },
      started_at: "2026-01-01T00:00:00Z",
      finished_at: null,
      totals: {
        items: suite.items.length,
        correct: null,
        cost_usd: 0,
        p50_ms: null,
        p95_ms: null,
        errors: 0,
      },
      source: "bench",
    }),
    items: suite.items.map((i) =>
      RunItem.parse({
        item_id: i.item_id,
        lang: i.lang,
        prediction: i.gold,
        gold: i.gold,
        correct: true,
        score: 1,
        prob: null,
        latency_ms: null,
        compute_ms: null,
        cost_usd: 0,
        usage: null,
        error: null,
      }),
    ),
  };
}

function fixture() {
  const drafts = checkDrafts();
  const mixed = fakeRun(drafts.mixed.source);
  const spans = fakeRun(drafts.ner.source);
  const retained = drafts.rows.find((r) => r.pool === "mixed" && r.id === "mp-001");
  if (!retained) throw Error("missing retained target");
  return { drafts, mixed, spans, retained };
}

function first(...args: Parameters<typeof replay>) {
  const [row] = replay(...args);
  if (!row) throw Error("no replay row");
  return row;
}

test("complete retained coverage scores the subset and budgets every addition", () => {
  const { drafts, mixed, spans } = fixture();
  const rows = replay(drafts, [spans, mixed]);
  expect(rows.map((r) => r.parent_suite)).toEqual([drafts.mixed.source, drafts.ner.source]);
  for (const [row, plan] of [
    [rows[0], drafts.mixed],
    [rows[1], drafts.ner],
  ] as const) {
    expect(row?.metric?.value).toBe(1);
    expect(row?.metric?.items).toBe(plan.keep.length);
    expect(row?.budget).toEqual({
      target_items: plan.keep.length + plan.add.length,
      unverified_historical: plan.keep.length,
      verified_reuse: 0,
      gap_items: plan.add.length,
      full_v2_inference_items: plan.keep.length + plan.add.length,
    });
    expect(row?.additions.length).toBe(plan.add.length);
    expect(row?.gaps.every((g) => g.reason === "new-target-item")).toBe(true);
    expect(row && "lineage" in row).toBe(false);
  }
});

test("incomplete or invalid entries are listed as gaps and leave the subset unscored", () => {
  const { drafts, mixed } = fixture();
  const patches: Record<string, object> = {
    "mp-001": { error: "timeout" },
    "mp-002": { prediction: null },
    "mp-003": { prediction: "not-an-option" },
    "mp-004": { choice_options: ["neutral", "negative", "positive"] },
  };
  const items = mixed.items
    .filter((i) => i.item_id !== "mp-005")
    .map((i) => ({ ...i, ...patches[i.item_id] }));
  const row = first(drafts, [{ ...mixed, items }]);
  expect(row.metric).toBeNull();
  expect(row.coverage.complete).toBe(false);
  expect(row.gaps.filter((g) => g.reason !== "new-target-item")).toEqual([
    { key: "en/mp-001", reason: "source-error" },
    { key: "en/mp-002", reason: "missing-prediction" },
    { key: "en/mp-003", reason: "invalid-prediction" },
    { key: "en/mp-004", reason: "source-options-changed" },
    { key: "en/mp-005", reason: "no-source-entry" },
  ]);
  expect(row.errors).toEqual([{ key: "en/mp-001", message: "timeout" }]);

  const blank = mixed.items.map((i) => (i.item_id === "mp-001" ? { ...i, error: "" } : i));
  const empty = first(drafts, [{ ...mixed, items: blank }]);
  expect(empty.gaps).toContainEqual({ key: "en/mp-001", reason: "source-error" });
  expect(empty.errors).toEqual([{ key: "en/mp-001", message: "" }]);
});

test("a gold-only edit rescored from stored predictions needs no extra dispatch", () => {
  const { drafts, mixed, retained } = fixture();
  const before = first(drafts, [mixed]);
  retained.gold = retained.options.find((o) => o !== retained.gold);
  const after = first(drafts, [mixed]);
  expect(after.metric?.value).toBe((drafts.mixed.keep.length - 1) / drafts.mixed.keep.length);
  expect(after.budget).toEqual(before.budget);
  expect(after.gaps).toEqual(before.gaps);
  expect(after.target.digest).not.toBe(before.target.digest);
});

test("a changed request invalidates the historical answer", () => {
  for (const change of [
    { input: "Rewritten." },
    { options: ["neutral", "negative", "positive"] },
    { lang: "fr" },
  ]) {
    const { drafts, mixed, retained } = fixture();
    Object.assign(retained, change);
    const row = first(drafts, [mixed]);
    expect(row.metric).toBeNull();
    expect(row.gaps).toContainEqual({ key: `${retained.lang}/mp-001`, reason: "request-changed" });
    expect(row.budget.unverified_historical).toBe(drafts.mixed.keep.length - 1);
  }
  const { drafts, retained } = fixture();
  const source = loadSuite(drafts.mixed.source).items.find((i) => i.item_id === retained.id);
  if (!source) throw Error("missing source item");
  expect(sameRequest(retained, source, "choice")).toBe(true);
  for (const bad of [
    { ...source, question: { ...source.question, instructions: "Be strict." } },
    { ...source, question: { ...source.question, type: "score" } },
    { ...source, input: { ...source.input, images: ["a.png"] } },
    { ...source, params: { threshold: 1 } },
  ])
    expect(sameRequest(retained, bad, "choice")).toBe(false);
});

test("wrong contract, mixed revisions and unknown entries refuse the whole source", () => {
  const { drafts, mixed, spans } = fixture();
  const [head, ...tail] = spans.items;
  if (!head) throw Error("empty run");
  const cases: [LoadedRun, string][] = [
    [
      { ...spans, items: [{ ...head, prediction: [{ relation: "owns" }] }, ...tail] },
      "wrong-contract",
    ],
    [
      { ...mixed, items: mixed.items.map((i, n) => (n ? i : { ...i, served_version: "test@2" })) },
      "mixed-revisions",
    ],
    [
      {
        ...mixed,
        items: mixed.items.map((i, n) => (n ? i : { ...i, observed_revision: "test@2" })),
      },
      "mixed-revisions",
    ],
    [
      { ...mixed, items: [...mixed.items, ...mixed.items.slice(0, 1).map(stray)] },
      "unknown-source-entry",
    ],
  ];
  for (const [run, reason] of cases) {
    const row = first(drafts, [run]);
    expect(row.metric).toBeNull();
    expect(row.budget.unverified_historical).toBe(0);
    expect(row.budget.gap_items).toBe(row.budget.target_items);
    expect(row.errors).toContainEqual({ key: null, message: reason });
  }
  expect(() => replay(drafts, [{ ...mixed, items: [...mixed.items, ...mixed.items] }])).toThrow();
});

function stray(item: LoadedRun["items"][number]) {
  return { ...item, item_id: "stray" };
}

test("output is deterministic and ignores stored correct, score and gold", () => {
  const { drafts, mixed, spans } = fixture();
  const output = (runs: LoadedRun[]) => JSON.stringify(replay(drafts, runs, { details: true }));
  const stale = [mixed, spans].map((run) => ({
    ...run,
    items: run.items.map((i) => ({ ...i, correct: false, score: 0, gold: "stale" })).reverse(),
  }));
  expect(output([...stale].reverse())).toBe(output([mixed, spans]));
  expect(first(drafts, [mixed], { details: true }).lineage?.length).toBe(
    drafts.mixed.keep.length + drafts.mixed.add.length,
  );
});

// Synthetic votes, never review evidence. Items in `answers` are adjudicated.
function stage(pool: Pool, answers: Record<string, string> = {}) {
  const lines = review(checkDrafts().rows, true)
    .filter((r) => r.pool === pool)
    .flatMap((r) => {
      const changed = answers[String(r.id)];
      const vote = (reviewer: string, role?: "adjudicator") => ({
        code: r.code,
        reviewer,
        answer: changed ?? r.gold,
        confidence: 1,
        ambiguous: false,
        reason: "test",
        ...(role ? { role } : {}),
      });
      const pair = [vote("test-a"), vote("test-b")];
      return changed ? [...pair, vote("test-c", "adjudicator")] : pair;
    });
  const root = mkdtempSync(join(tmp, `${pool}-`));
  const votes = join(root, "votes.jsonl");
  writeFileSync(votes, lines.map((v) => `${JSON.stringify(v)}\n`).join(""));
  const dir = join(root, "staged");
  return { dir, ...freeze(pool, votes, dir) };
}

const snapshot = (dir: string) => readdirSync(dir, { recursive: true }).map(String).sort();

test("a staged pool round trips and is scored against signed gold without writes", () => {
  const { drafts, mixed, spans } = fixture();
  for (const [pool, plan] of [
    ["mixed", drafts.mixed],
    ["spans", drafts.ner],
  ] as const) {
    const { dir, hash } = stage(pool);
    const before = snapshot(dir);
    const rows = replay(drafts, [mixed, spans], { staged: dir });
    expect(rows.map((r) => r.parent_suite)).toEqual([plan.source]);
    expect(rows[0]?.target).toMatchObject({ status: "staged", suite_hash: hash });
    expect(rows[0]?.metric?.value).toBe(1);
    expect(snapshot(dir)).toEqual(before);
  }

  const { dir } = stage("mixed", { "mp-001": "negative", "mp-003": "positive" });
  const row = first(drafts, [mixed], { staged: dir, details: true });
  const total = drafts.mixed.keep.length;
  expect(row.metric?.value).toBe((total - 2) / total);
  expect(row.lineage?.find((l) => l.key === "en/mp-001")).toMatchObject({
    signed_gold: "negative",
  });
});

test("tampered or outdated staging is refused", () => {
  const { drafts, mixed, retained } = fixture();
  const { dir } = stage("mixed");
  const run = () => replay(drafts, [mixed], { staged: dir });
  const suite = "decision/mixed-v2";
  const edits: [string, (text: string) => string][] = [
    [`${suite}/suite.yaml`, (t) => `${t}\n`],
    [`${suite}/items/en.jsonl`, (t) => t.replace('"gold":"positive"', '"gold":"negative"')],
    ["source-map.json", (t) => t.replace('"kept"', '"added"')],
    ["signoff.json", (t) => t.replace('"reason": "test"', '"reason": "edited"')],
    ["signoff.json", (t) => t.replace(/sha256:[0-9a-f]{64}/, `sha256:${"0".repeat(64)}`)],
  ];
  for (const [file, edit] of edits) {
    const path = join(dir, file);
    const original = readFileSync(path, "utf8");
    const tampered = edit(original);
    expect(tampered).not.toBe(original);
    writeFileSync(path, tampered);
    expect(run).toThrow(/staging/);
    writeFileSync(path, original);
  }
  expect(run).not.toThrow();

  const extra = join(dir, suite, "items", "fr.jsonl");
  writeFileSync(extra, "");
  expect(run).toThrow(/unexpected files/);
  rmSync(extra);

  retained.gold = retained.options.find((o) => o !== retained.gold);
  expect(run).toThrow(/adjudicator/);
});

test("unknown arguments and deployments fail closed", () => {
  expect(parseArgs(["--details", "--deployment", "a"])).toEqual({ details: true, deployment: "a" });
  expect(parseArgs(["--staged", "dir"])).toEqual({ staged: "dir" });
  for (const bad of [
    ["--nope"],
    ["--deployment"],
    ["--deployment", "--details"],
    ["--staged"],
    ["--staged", "a", "--staged", "b"],
    ["extra"],
  ])
    expect(() => parseArgs(bad)).toThrow();
  const { drafts, mixed } = fixture();
  expect(() => replay(drafts, [mixed], { deployment: "missing" })).toThrow();
});
