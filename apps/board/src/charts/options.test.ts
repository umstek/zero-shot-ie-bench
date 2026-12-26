import { expect, test } from "bun:test";
import type { NerMetrics } from "../types";
import { compareNerEntries, type NerEntry, nerF1BarOption } from "./options";

const prf = (f1: number | null) => ({
  tp: 0,
  fp: 0,
  fn: 0,
  precision: f1,
  recall: f1,
  f1,
});

const scored = (f1: number | null): NerMetrics => ({
  status: "scored",
  documents: 2,
  strict: prf(f1),
  overlap: prf(f1),
  per_label: {},
});

const entry = (display: string, exact: number, ner?: NerMetrics): NerEntry => ({
  display,
  platform: "p",
  kind: "local",
  exact,
  ner,
  documents: 2,
  p50Ms: null,
  suite: "ner/graded-pool",
  startedAt: "2026-01-01",
});

const entries = [
  entry("summary", 1, { status: "summary" }),
  entry("invalid", 0, { status: "invalid", documents: 2, invalid_documents: 2 }),
  entry("unavailable", 1, { status: "unavailable", reason: "run has errors" }),
  entry("missing", 1),
  entry("empty", 1, scored(null)),
  entry("low", 0.9, scored(0.4)),
  entry("zero", 0.5, scored(0)),
  entry("high", 0.1, scored(0.8)),
];

test("the NER chart plots only eligible span F1, never document exact match", () => {
  expect(nerF1BarOption(entries)).toMatchObject({
    yAxis: { data: ["high", "low", "zero"] },
    series: [{ data: [80, 40, 0] }],
  });
});

test("NER rows rank by span F1, then the unscored by name", () => {
  expect([...entries].sort(compareNerEntries).map((e) => e.display)).toEqual([
    "high",
    "low",
    "zero",
    "empty",
    "invalid",
    "missing",
    "summary",
    "unavailable",
  ]);
});
