import { describe, expect, test } from "bun:test";
import type { RunItemOut as RunItem, RunMetaOut as RunMeta } from "@zsib/schema";
import { aggregateRun } from "../src/aggregate.ts";
import { loadNerSuite } from "../src/load.ts";
import { parseSpans, type SpanTriple } from "../src/ner.ts";
import { type NerSuite, nerItemKey } from "../src/ner-metrics.ts";

const labels = new Set(["person", "location", "product"]);
const span = (start: number, end: number, label: string): SpanTriple => ({ start, end, label });

const suiteOf = (...docs: { id: string; text: string; gold: SpanTriple[] }[]): NerSuite => ({
  hash: "sha256:s",
  items: new Map(docs.map(({ id, text, gold }) => [nerItemKey("en", id), { text, gold, labels }])),
});

const meta = (over: Record<string, unknown> = {}): RunMeta =>
  ({
    run_id: "r1",
    status: "ok",
    deployment: "x.y",
    model_version: "x@1",
    where: { kind: "hosted", provider: "openrouter" },
    suite: "ner/graded-pool",
    suite_version: 1,
    suite_hash: "sha256:s",
    started_at: "2026-10-24T00:00:00Z",
    totals: { items: 2, correct: null, cost_usd: 0, p50_ms: null, p95_ms: null, errors: 0 },
    source: "bench",
    ...over,
  }) as unknown as RunMeta;

const item = (id: string, prediction: unknown, over: Partial<RunItem> = {}): RunItem =>
  ({
    item_id: id,
    lang: "en",
    prediction,
    gold: null,
    correct: false,
    cost_usd: 0,
    latency_ms: null,
    compute_ms: null,
    error: null,
    ...over,
  }) as RunItem;

const suite = suiteOf(
  { id: "a", text: "Ann Lee met Bo in Rome", gold: [span(0, 7, "person"), span(12, 14, "person")] },
  { id: "b", text: "nothing here", gold: [] },
);

describe("parseSpans", () => {
  const text = "Ann in Rome";

  test("accepts triples and span objects, dedups, keeps an empty list", () => {
    expect(
      parseSpans([[0, 3, "person"], { start: 0, end: 3, label: "person" }], text, labels),
    ).toEqual([span(0, 3, "person")]);
    expect(parseSpans([], text, labels)).toEqual([]);
  });

  test("offsets count code points, not UTF-16 units", () => {
    // 6 code points, 8 UTF-16 units
    const emoji = "🎉🎉 Ann";
    expect(parseSpans([[3, 6, "person"]], emoji, labels)).toEqual([span(3, 6, "person")]);
    expect(parseSpans([[5, 8, "person"]], emoji, labels)).toBeNull();
  });

  test.each<[string, unknown]>([
    ["null", null],
    ["a string", "Ann"],
    ["a null entry", [null]],
    ["a short tuple", [[0, 3]]],
    ["a long tuple", [[0, 3, "person", 1]]],
    ["a fractional offset", [[0.5, 3, "person"]]],
    ["a string offset", [["0", 3, "person"]]],
    ["a negative offset", [[-1, 3, "person"]]],
    ["an empty range", [[3, 3, "person"]]],
    ["a reversed range", [[3, 0, "person"]]],
    ["an out-of-bounds end", [[0, 12, "person"]]],
    ["an unknown label", [[0, 3, "company"]]],
    [
      "a relation",
      [{ subject: { start: 0, end: 3 }, relation: "residence", object: { start: 7, end: 11 } }],
    ],
    ["a relation with offsets", [{ start: 0, end: 3, label: "person", relation: "owns" }]],
    ["one bad entry among good ones", [[0, 3, "person"], {}]],
  ])("rejects %s", (_name, raw) => {
    expect(parseSpans(raw, text, labels)).toBeNull();
  });
});

describe("aggregateRun ner metrics", () => {
  test("span F1 is pooled over spans and differs from document exact match", () => {
    const agg = aggregateRun(
      meta(),
      [
        // one exact, one boundary error, one valid label absent from gold
        item("a", [
          [0, 7, "person"],
          [12, 15, "person"],
          [18, 22, "product"],
        ]),
        item("b", [], { correct: true }),
      ],
      suite,
    );
    expect(agg.accuracy).toBe(0.5);
    if (agg.ner?.status !== "scored") throw new Error("expected scored");
    expect(agg.ner.documents).toBe(2);
    expect(agg.ner.strict).toMatchObject({ tp: 1, fp: 2, fn: 1 });
    expect(agg.ner.strict.precision).toBeCloseTo(1 / 3, 12);
    expect(agg.ner.strict.recall).toBeCloseTo(1 / 2, 12);
    expect(agg.ner.strict.f1).toBeCloseTo(0.4, 12);
    expect(agg.ner.overlap).toMatchObject({ tp: 2, fp: 1, fn: 0 });
    expect(agg.ner.overlap.f1).toBeCloseTo(0.8, 12);
    expect(agg.ner.per_label).toEqual({
      person: { tp: 1, fp: 1, fn: 1 },
      product: { tp: 0, fp: 1, fn: 0 },
    });
  });

  test("an all-empty corpus is unscored while documents still match exactly", () => {
    const empty = suiteOf({ id: "b", text: "nothing here", gold: [] });
    const agg = aggregateRun(meta(), [item("b", [], { correct: true })], empty);
    expect(agg.accuracy).toBe(1);
    if (agg.ner?.status !== "scored") throw new Error("expected scored");
    const none = { tp: 0, fp: 0, fn: 0, precision: null, recall: null, f1: null };
    expect(agg.ner.strict).toEqual(none);
    expect(agg.ner.overlap).toEqual(none);
  });

  test("empty predictions against gold spans score zero recall, not precision", () => {
    const agg = aggregateRun(meta(), [item("a", []), item("b", [])], suite);
    if (agg.ner?.status !== "scored") throw new Error("expected scored");
    expect(agg.ner.strict).toMatchObject({ fn: 2, precision: null, recall: 0, f1: 0 });
  });

  test.each<[string, unknown]>([
    ["null", null],
    ["a relation", [{ subject: {}, relation: "r", object: {} }]],
    ["an unknown label", [[0, 7, "animal"]]],
  ])("%s prediction is invalid, never empty", (_name, prediction) => {
    const agg = aggregateRun(meta(), [item("a", prediction), item("b", [])], suite);
    expect(agg.ner).toEqual({ status: "invalid", documents: 2, invalid_documents: 1 });
  });

  test("incomplete, errored or mismatched runs are unavailable", () => {
    const full = [item("a", []), item("b", [])];
    const cases = [
      aggregateRun(meta(), [item("a", [])], suite),
      aggregateRun(meta(), [item("a", []), item("a", [])], suite),
      aggregateRun(meta(), [item("a", []), item("z", [])], suite),
      aggregateRun(meta(), [item("a", []), item("b", null, { error: "timeout" })], suite),
      aggregateRun(meta({ status: "partial" }), full, suite),
      aggregateRun(meta({ status: "deferred" }), [], suite),
      aggregateRun(meta({ suite_hash: "sha256:other" }), full, suite),
      aggregateRun(meta(), full),
    ];
    expect(cases.map((c) => c.ner?.status)).toEqual(cases.map(() => "unavailable"));
  });

  test("recorded totals stay a summary and keep their document exact rate", () => {
    const agg = aggregateRun(
      meta({
        source: "legacy-v0",
        totals: { items: 2, correct: 2, cost_usd: 0, p50_ms: null, p95_ms: null, errors: 0 },
      }),
      [item("a", null, { correct: null }), item("b", null, { correct: null })],
      suite,
    );
    expect(agg.accuracy).toBe(1);
    expect(agg.ner).toEqual({ status: "summary" });
  });

  test("other suites carry no ner block", () => {
    const agg = aggregateRun(meta({ suite: "decision/mixed-pool" }), [item("a", [])], suite);
    expect("ner" in agg).toBe(false);
  });

  test("loadNerSuite reproduces the recorded suite hash", () => {
    const loaded = loadNerSuite("ner/graded-pool");
    expect(loaded.hash).toBe(
      "sha256:35af2f255ac13427a43c7d44aca9eed9b5b10f8e3b9ee714238df497ab9f1fd2",
    );
    expect(loaded.items.size).toBeGreaterThan(0);
  });
});
