import { describe, expect, test } from "bun:test";
import type { RunItemOut as RunItem, RunMetaOut as RunMeta } from "@zsib/schema";
import { aggregateRun, languageScore, percentile } from "../src/aggregate.ts";

const meta = {
  run_id: "r1",
  status: "ok",
  deferred_reason: null,
  deployment: "x.y",
  model_version: "x@1",
  served_version: null,
  where: { kind: "hosted", provider: "openrouter" },
  suite: "decision/mixed-pool",
  suite_version: 1,
  suite_hash: "sha256:0",
  params: {},
  params_hash: null,
  bench: { version: "0.1.0", git_sha: "000" },
  started_at: "2026-10-24T00:00:00Z",
  finished_at: null,
  totals: { items: 0, correct: null, cost_usd: 0, p50_ms: null, p95_ms: null, errors: 0 },
  source: "bench",
} as unknown as RunMeta;

const item = (over: Partial<RunItem>): RunItem =>
  ({
    item_id: "i",
    lang: "en",
    prediction: null,
    gold: null,
    correct: true,
    score: null,
    prob: null,
    latency_ms: null,
    compute_ms: null,
    cost_usd: 0,
    usage: null,
    error: null,
    ...over,
  }) as RunItem;

describe("percentile", () => {
  test("nearest-rank on small arrays", () => {
    expect(percentile([1, 2, 3, 4], 50)).toBe(2);
    expect(percentile([1, 2, 3, 4], 95)).toBe(4);
    expect(percentile([], 50)).toBeNull();
  });
});

describe("aggregateRun", () => {
  test("accuracy, cost, latency, per-language split", () => {
    const items = [
      item({ lang: "en", correct: true, latency_ms: 10, cost_usd: 0.001 }),
      item({ lang: "en", correct: false, latency_ms: 30, cost_usd: 0.001 }),
      item({ lang: "si", correct: true, latency_ms: 20, cost_usd: 0.002 }),
      item({ lang: "si", correct: null, error: "timeout", latency_ms: 40 }),
    ];
    const agg = aggregateRun(meta, items);
    expect(agg.items).toBe(4);
    expect(agg.correct).toBe(2);
    expect(agg.accuracy).toBeCloseTo(2 / 3);
    expect(agg.cost_usd).toBeCloseTo(0.004);
    expect(agg.errors).toBe(1);
    expect(agg.p50_ms).toBe(20); // sorted [10,20,30,40], nearest-rank: ceil(.5*4)=2 → index 1
  });

  test("unscored run yields null accuracy", () => {
    const agg = aggregateRun(meta, [item({ correct: null })]);
    expect(agg.accuracy).toBeNull();
    expect(agg.correct).toBeNull();
  });

  test("legacy summary run falls back to recorded totals", () => {
    const summaryMeta = {
      ...meta,
      totals: { items: 18, correct: 16, cost_usd: 0.004, p50_ms: 210, p95_ms: 400, errors: 0 },
    } as unknown as RunMeta;
    const agg = aggregateRun(
      summaryMeta,
      Array.from({ length: 18 }, () => item({ correct: null })),
    );
    expect(agg.correct).toBe(16);
    expect(agg.accuracy).toBeCloseTo(16 / 18);
    expect(agg.p50_ms).toBe(210);
    expect(agg.cost_usd).toBeCloseTo(0.004);
  });

  describe("calibration", () => {
    test("mean per-item Brier and 10-bin ECE over items with a distribution", () => {
      const agg = aggregateRun(meta, [
        // (0.8−1)² + 0.1² + 0.1² = 0.06
        item({
          prediction: "a",
          gold: "a",
          correct: true,
          prob: 0.8,
          probs: { a: 0.8, b: 0.1, c: 0.1 },
          choice_options: ["a", "b", "c"],
        }),
        // (0.4−1)² + 0.6² + 0² = 0.72
        item({
          prediction: "b",
          gold: "a",
          correct: false,
          prob: 0.6,
          probs: { a: 0.4, b: 0.6, c: 0 },
          choice_options: ["a", "b", "c"],
        }),
        item({ prediction: "a", gold: "a", correct: true }),
      ]);
      expect(agg.brier).toBeCloseTo((0.06 + 0.72) / 2, 12);
      // one sample per bin: ½·|1 − 0.8| + ½·|0 − 0.6|
      expect(agg.ece).toBeCloseTo(0.4, 12);
    });

    test("null, not 0, when no item stored probabilities", () => {
      const agg = aggregateRun(meta, [
        item({ prediction: "a", gold: "a", correct: true }),
        item({ prediction: "b", gold: "a", correct: false }),
      ]);
      expect(agg.brier).toBeNull();
      expect(agg.ece).toBeNull();
    });

    test("an incomplete stored distribution is skipped, not scored", () => {
      // the map drops option c
      const agg = aggregateRun(meta, [
        item({
          prediction: "a",
          gold: "a",
          correct: true,
          prob: 1,
          probs: { a: 1, b: 0 },
          choice_options: ["a", "b", "c"],
        }),
      ]);
      expect(agg.brier).toBeNull();
      expect(agg.ece).toBeNull();
    });

    test("a picked-label probability without a distribution still feeds ECE", () => {
      const agg = aggregateRun(meta, [
        item({ prediction: "a", gold: "a", correct: true, prob: 0.9 }),
        item({ prediction: "a", gold: "a", correct: true, prob: 0.9 }),
        item({ prediction: "b", gold: "a", correct: false, prob: 0.9 }),
      ]);
      expect(agg.brier).toBeNull();
      expect(agg.ece).toBeCloseTo(Math.abs(2 / 3 - 0.9), 12);
    });

    test("older records use the stored distribution labels independently of the live suite", () => {
      const agg = aggregateRun(meta, [
        item({ prediction: "a", gold: "a", correct: true, probs: { a: 0.75, b: 0.25 } }),
      ]);
      expect(agg.brier).toBeCloseTo(0.0625 + 0.0625, 12);
      expect(agg.ece).toBeCloseTo(0.25, 12);
    });

    test("an unexpected picked label is excluded from ECE", () => {
      const agg = aggregateRun(meta, [
        item({
          prediction: "other",
          gold: "a",
          correct: false,
          prob: 1,
          choice_options: ["a", "b"],
        }),
      ]);
      expect(agg.ece).toBeNull();
    });
  });
});

test("language scores split naming a language from reading it", () => {
  const items = [
    { item_id: "lg-01", correct: true },
    { item_id: "lg-02", correct: false },
    { item_id: "rd-01", correct: true },
    { item_id: "which-cy", correct: true },
    { item_id: "understand-cy", correct: false },
  ];
  expect(languageScore(items)).toEqual({
    which: { correct: 2, total: 3 },
    read: { correct: 1, total: 2 },
  });
});
