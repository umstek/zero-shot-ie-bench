import { expect, test } from "bun:test";
import { createHash } from "node:crypto";
import { pairScore } from "../packages/lake/src/aggregate";
import { loadRuns } from "../packages/lake/src/load";
import { loadSuite } from "../packages/lake/src/suite";
import { scoreItem, totals, workerRequest } from "./import-v2";

const items = (id: string) => loadSuite(id).items;
const answer = (item_id: string, prediction: unknown, error: string | null = null) => ({
  item_id,
  prediction,
  prob: null,
  error,
  compute_ms: 5,
  cost_usd: 0.5,
});

test("errors, refusals, missing labels and unknown labels all count as wrong", () => {
  const [item] = items("decision/hard-v2");
  if (!item) throw Error("empty suite");
  const score = (p: unknown, e?: string) => scoreItem(item, answer(item.item_id, p, e)).correct;
  expect(score(item.gold)).toBe(true);
  expect(score("sideways")).toBe(false);
  expect(score(null)).toBe(false);
  expect(score(null, "model refused")).toBe(false);
  expect(score(item.gold, "timeout")).toBe(false);
});

test("spans must match the whole document", () => {
  const item = items("ner/spans-v2").find((i) => Array.isArray(i.gold) && i.gold.length > 1);
  if (!item || !Array.isArray(item.gold)) throw Error("no document");
  expect(scoreItem(item, answer(item.item_id, item.gold)).correct).toBe(true);
  expect(scoreItem(item, answer(item.item_id, item.gold.slice(1))).correct).toBe(false);
});

test("totals keep the full denominator and every charge", () => {
  const [a, b] = items("decision/mixed-v2");
  if (!a || !b) throw Error("empty suite");
  const rows = [
    scoreItem(a, answer(a.item_id, a.gold)),
    scoreItem(b, answer(b.item_id, null, "timeout")),
  ];
  expect(totals(rows, true)).toEqual({
    items: 2,
    correct: 1,
    cost_usd: 1,
    p50_ms: 5,
    p95_ms: 5,
    errors: 1,
  });
});

test("a request hash covers the text, options, instructions and descriptions", () => {
  const [item] = items("decision/mixed-v2");
  if (!item) throw Error("empty suite");
  const { id, hash } = workerRequest("decision/mixed-v2", item);
  expect(id).toBe(`${item.item_id}#d`);
  const { options, type } = item.question;
  const bare = JSON.stringify({ id, input: item.input, question: { type, options } });
  expect(hash).not.toBe(createHash("sha256").update(bare).digest("hex"));
});

test("a pair counts only when both members are present and right", () => {
  const row = (item_id: string, correct: boolean) => ({ item_id, correct });
  const rows = [
    row("ct-01a", true),
    row("ct-01b", true),
    row("ct-02a", true),
    row("ct-02b", false),
  ];
  expect(pairScore([...rows, row("ct-03a", true), row("ct-04a", true)])).toEqual({
    correct: 1,
    total: 3,
  });
});

test("imported runs cover their whole signed suite", () => {
  for (const { meta, items: rows } of loadRuns().filter((r) => r.meta.source === "import:v2")) {
    const suite = loadSuite(meta.suite);
    expect(meta.suite_hash).toBe(suite.hash);
    expect(rows.map((r) => r.item_id)).toEqual(suite.items.map((i) => i.item_id));
  }
});
