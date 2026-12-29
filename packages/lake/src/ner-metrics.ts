// Corpus span metrics for one NER run (docs/plan/09-results.md). Scored only
// from per-item typed span predictions covering the whole suite; recorded
// totals and document exact match never stand in for span counts.
import type { RunItemOut as RunItem, RunMetaOut as RunMeta } from "@zsib/schema";
import {
  aggregateNer,
  type NerItemScore,
  type Prf,
  parseSpans,
  type SpanTriple,
  scoreNer,
} from "./ner.ts";

export const NER_SUITES = [
  "ner/graded-pool",
  "ner/canary",
  "ner/spans-v2",
  "ner/records-v2",
] as const;

/** What a run is validated against; see `loadNerSuite`. */
export type NerSuite = {
  hash: string;
  /** keyed by `nerItemKey` */
  items: ReadonlyMap<string, { text: string; labels: ReadonlySet<string>; gold: SpanTriple[] }>;
};

/** A ratio with a zero denominator is unscored (null), not 0 or 1. */
export type NerCorpusPrf = {
  tp: number;
  fp: number;
  fn: number;
  precision: number | null;
  recall: number | null;
  f1: number | null;
};

export type NerMetrics =
  | {
      status: "scored";
      documents: number;
      strict: NerCorpusPrf;
      overlap: NerCorpusPrf;
      /** strict counts, only for labels present in gold or predictions */
      per_label: Record<string, { tp: number; fp: number; fn: number }>;
    }
  /** recorded totals only, no per-item predictions */
  | { status: "summary" }
  /** every item answered, but some answers are not typed spans */
  | { status: "invalid"; documents: number; invalid_documents: number }
  /** the run cannot be compared with the suite */
  | { status: "unavailable"; reason: string };

export function nerItemKey(lang: string, itemId: string): string {
  return JSON.stringify([lang, itemId]);
}

function corpusPrf({ tp, fp, fn, precision, recall, f1 }: Prf): NerCorpusPrf {
  return {
    tp,
    fp,
    fn,
    precision: tp + fp > 0 ? precision : null,
    recall: tp + fn > 0 ? recall : null,
    f1: tp + fp + fn > 0 ? f1 : null,
  };
}

const unavailable = (reason: string): NerMetrics => ({ status: "unavailable", reason });

export function nerMetrics(meta: RunMeta, items: RunItem[], suite?: NerSuite): NerMetrics {
  if (meta.status === "failed" || meta.status === "deferred") {
    return unavailable(`run ${meta.status}`);
  }
  if (items.every((i) => i.prediction == null && i.correct == null && i.error == null)) {
    return { status: "summary" };
  }
  if (!suite) return unavailable("suite not loaded");
  if (meta.suite_hash !== suite.hash) return unavailable("suite hash mismatch");
  const keys = new Set(items.map((i) => nerItemKey(i.lang, i.item_id)));
  if (
    keys.size !== items.length ||
    keys.size !== suite.items.size ||
    [...keys].some((key) => !suite.items.has(key))
  ) {
    return unavailable("incomplete suite coverage");
  }
  if (meta.status !== "ok" || items.some((i) => i.error != null)) {
    return unavailable("run has errors");
  }

  const scores: NerItemScore[] = [];
  for (const item of items) {
    const source = suite.items.get(nerItemKey(item.lang, item.item_id));
    if (!source) continue;
    const spans = parseSpans(item.prediction, source.text, source.labels);
    if (spans) scores.push(scoreNer(spans, source.gold));
  }
  if (scores.length !== items.length) {
    return {
      status: "invalid",
      documents: items.length,
      invalid_documents: items.length - scores.length,
    };
  }

  const corpus = aggregateNer(scores);
  return {
    status: "scored",
    documents: corpus.items,
    strict: corpusPrf(corpus.strict),
    overlap: corpusPrf(corpus.partial),
    per_label: Object.fromEntries(
      Object.entries(corpus.per_label).map(([label, { tp, fp, fn }]) => [label, { tp, fp, fn }]),
    ),
  };
}
