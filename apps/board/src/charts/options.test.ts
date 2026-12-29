import { expect, test } from "bun:test";
import type { V2Row } from "../lib/v2";
import type { NerMetrics } from "../types";
import {
  compareNerEntries,
  type NerEntry,
  nerF1BarOption,
  v2Points,
  v2ScatterOption,
  v2SpanPoints,
} from "./options";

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

test("v2 points add both sets up and leave out rows with only one", () => {
  const run = (correct: number, p50_ms: number, suite: string) => ({
    correct,
    items: 48,
    status: "ok",
    accuracy: correct / 48,
    p50_ms,
    suite,
    started_at: "2026-12-27",
  });
  const row = (display: string, ms: number, main: number, hard?: number) =>
    ({
      deployment: { deployment_id: display, display, kind: "local", runner: "r" },
      main: run(main, ms, "main"),
      ...(hard === undefined ? {} : { hard: run(hard, 9999, "hard") }),
    }) as unknown as V2Row;
  const points = v2Points([row("fast", 10, 40, 32), row("best", 50, 48, 48), row("easy", 1, 48)]);
  expect(points.map((p) => [p.display, p.accuracy, p.p50Ms])).toEqual([
    ["fast", 0.75, 10],
    ["best", 1, 50],
  ]);
  expect(v2Points([row("easy", 1, 48)])).toHaveLength(1);
  const option = v2ScatterOption(
    [...points, { ...points[0], p50Ms: 90 } as (typeof points)[0]],
    "speed",
  );
  expect(v2ScatterOption(points, "speed")).toMatchObject({ xAxis: { type: "value" } });
  expect(
    v2ScatterOption([...points, ...v2Points([row("slow", 500, 1, 1)])], "speed"),
  ).toMatchObject({
    xAxis: { type: "log" },
  });
  expect(option).toMatchObject({
    yAxis: { min: 70 },
    series: [
      { data: [{ value: [10, 75] }, { value: [50, 100] }] },
      { data: [{ label: { show: true } }, { label: { show: true } }, { label: { show: false } }] },
    ],
  });
});

test("name-finding points use strict F1 and leave out rows without a score", () => {
  const row = (display: string, ner?: NerMetrics) =>
    ({
      deployment: { deployment_id: display, display, kind: "local", runner: "r" },
      spans: { suite: "ner/spans-v2", accuracy: 1, p50_ms: 5, started_at: "2026-12-29", ner },
    }) as unknown as V2Row;
  const rows = [
    row("good", scored(0.8)),
    row("zero", scored(0)),
    row("no score", { status: "unavailable", reason: "run has errors" }),
    row("old"),
  ];
  expect(v2SpanPoints(rows, "spans").map((p) => [p.display, p.accuracy])).toEqual([
    ["good", 0.8],
    ["zero", 0],
  ]);
  expect(v2SpanPoints(rows, "records")).toEqual([]);
});
