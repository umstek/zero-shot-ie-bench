// Pure aggregation over run items — no filesystem here so tests can drive it.
// Docs: docs/plan/02-architecture.md (metrics per track), 04 (run shapes).
import type { RunItemOut as RunItem, RunMetaOut as RunMeta } from "@zsib/schema";
import {
  brierScore,
  type CalibrationSample,
  expectedCalibrationError,
  optionDistribution,
} from "./calibration.ts";
import { type FieldScore, scoreFields, sumFields } from "./fields.ts";
import { NER_SUITES, type NerMetrics, type NerSuite, nerMetrics } from "./ner-metrics.ts";

export * from "./ner-metrics.ts";

export type LangMetrics = {
  lang: string;
  items: number;
  correct: number | null;
  accuracy: number | null;
};

export type RunAggregate = {
  run_id: string;
  deployment: string;
  model_version: string;
  suite: string;
  suite_version: number;
  status: string;
  source: string;
  started_at: string;
  where: { kind: string; provider?: string; endpoint?: string; machine?: string };
  items: number;
  correct: number | null;
  accuracy: number | null;
  cost_usd: number;
  errors: number;
  p50_ms: number | null;
  p95_ms: number | null;
  // calibration, over the items that stored probabilities: mean per-item
  // Brier (needs the full option distribution) and 10-bin ECE (needs the
  // picked label's probability). null when no item qualifies — every run
  // from before probabilities were captured, not 0.
  brier: number | null;
  ece: number | null;
  /** span metrics, only on `NER_SUITES` runs; `accuracy` stays document exact
   *  match */
  ner?: NerMetrics;
  /** contrast-v2 only: pairs with both members right, of all scored pairs */
  pairs?: { correct: number; total: number };
  /** language suites only: naming the language, and reading it */
  languages?: Record<"which" | "read", { correct: number; total: number }>;
  /** typed-extract only: field counts; `accuracy` needs a whole document right */
  fields?: FieldScore;
  per_language: LangMetrics[];
  // legacy-v0 bookkeeping: row order in the v0 README table (arrival order),
  // the sort tiebreak where v0 used the repo's arrival history
  v0_rank: number | null;
  // legacy-v0 bookkeeping: the v0 cost table's per-question figure (four
  // providers reported tokens but no $, so v0 derived it from list prices)
  v0_per_question: number | null;
  // legacy-v0 bookkeeping: authoritative per-tier rates (by_tier) when
  // per-language rounding disagrees by an item
  v0_tiers: Record<string, number> | null;
  // legacy-v0 bookkeeping: verbatim s/question cells (v0's formatting is
  // irregular — trailing zeros kept on some rows, dropped on others)
  v0_cells: { name?: string; cls_s?: string; ner_s?: string } | null;
  // legacy-v0 bookkeeping: the v0 cost-table row (verbatim name, values,
  // row order; four providers' $ were list-price derived at v0 time)
  v0_cost: {
    row: number;
    name: string | null;
    c48: string;
    c54: string;
    perq: string;
    suppressed?: boolean;
  } | null;
};

export function percentile(sortedValues: number[], p: 50 | 95): number | null {
  if (sortedValues.length === 0) return null;
  // nearest-rank percentile
  const rank = Math.ceil((p / 100) * sortedValues.length);
  const idx = Math.min(Math.max(rank, 1), sortedValues.length) - 1;
  return sortedValues[idx] ?? null;
}

/** Its answer rests on a rule that only the reviewers were given (a quoted rating
 *  alone is neutral), so the pair is asked and stored but not scored. */
export const UNSCORED_PAIRS = new Set(["ct-04"]);

/** Pair members share an ID up to a final "a" or "b". A half pair counts as wrong. */
export function pairScore(items: Pick<RunItem, "item_id" | "correct">[]) {
  const pairs = new Map<string, boolean[]>();
  for (const { item_id, correct } of items) {
    const id = item_id.slice(0, -1);
    if (UNSCORED_PAIRS.has(id)) continue;
    pairs.set(id, [...(pairs.get(id) ?? []), correct === true]);
  }
  const right = [...pairs.values()].filter((p) => p.length === 2 && p.every(Boolean));
  return { correct: right.length, total: pairs.size };
}

/** Text items are numbered lg- and rd-, spoken ones which- and understand-. */
export function languageScore(items: Pick<RunItem, "item_id" | "correct">[]) {
  const part = (prefix: RegExp) => {
    const own = items.filter((i) => prefix.test(i.item_id));
    return { correct: own.filter((i) => i.correct === true).length, total: own.length };
  };
  return { which: part(/^(lg|which)-/), read: part(/^(rd|understand)-/) };
}

export function aggregateRun(meta: RunMeta, items: RunItem[], suite?: NerSuite): RunAggregate {
  // local runs: the runner's server-measured compute_ms is the latency of
  // record (docs/plan/02) — HTTP round-trip stays on the item but never
  // pollutes the percentiles
  const preferCompute = meta.where.kind === "local";
  const latencies = items
    .map((i) => (preferCompute && typeof i.compute_ms === "number" ? i.compute_ms : i.latency_ms))
    .filter((v): v is number => typeof v === "number")
    .sort((a, b) => a - b);
  const scored = items.filter((i) => typeof i.correct === "boolean");
  const correct = scored.filter((i) => i.correct === true).length;

  // legacy summary runs (source legacy-v0) may carry only totals — e.g. the
  // v0 NER columns recorded rates, not per-item predictions. Per-item truth
  // wins when present; recorded totals are the fallback.
  const totalsCorrect =
    scored.length === 0 && typeof meta.totals.correct === "number" ? meta.totals.correct : null;
  const totalsItems = typeof meta.totals.items === "number" ? meta.totals.items : 0;
  const effectiveCorrect = scored.length > 0 ? correct : totalsCorrect;
  const effectiveDenominator = scored.length > 0 ? scored.length : totalsItems;
  const accuracy =
    effectiveCorrect !== null && effectiveDenominator > 0
      ? effectiveCorrect / effectiveDenominator
      : null;

  const byLang = new Map<string, { items: number; correct: number; scored: number }>();
  for (const i of items) {
    const lang = i.lang ?? "unknown";
    const agg = byLang.get(lang) ?? { items: 0, correct: 0, scored: 0 };
    agg.items += 1;
    if (typeof i.correct === "boolean") {
      agg.scored += 1;
      if (i.correct) agg.correct += 1;
    }
    byLang.set(lang, agg);
  }
  // legacy multilingual runs recorded per-language RATES only (items carry
  // correct:null); the rates ride on the meta and stand in per language
  const v0Rates = (meta as { v0_per_language?: Record<string, number> }).v0_per_language;
  if (v0Rates && scored.length === 0) {
    for (const [lang, rate] of Object.entries(v0Rates)) {
      const agg = byLang.get(lang);
      if (agg && agg.scored === 0) {
        agg.scored = agg.items;
        // round per language, the same derivation the v0 tables used
        agg.correct = Math.round(rate * agg.items);
      }
    }
  }

  // calibration over the items that stored probabilities — a run from
  // before they were captured has none, and reads null rather than 0
  const brierScores: number[] = [];
  const calibration: CalibrationSample[] = [];
  for (const i of items) {
    if (typeof i.correct !== "boolean") continue;
    const options = i.choice_options;
    if (i.probs != null) {
      // a stored distribution counts only when it is a complete one, and its
      // picked-label entry is the confidence — never the bare `prob` beside it
      const dist = optionDistribution(i.probs, options);
      if (!dist) continue;
      if (typeof i.gold === "string" && Object.hasOwn(dist, i.gold)) {
        brierScores.push(brierScore(dist, i.gold, Object.keys(dist)));
      }
      const own =
        typeof i.prediction === "string" && Object.hasOwn(dist, i.prediction)
          ? dist[i.prediction]
          : undefined;
      if (own !== undefined) calibration.push({ prob: own, correct: i.correct });
    } else if (
      typeof i.prob === "number" &&
      i.prob >= 0 &&
      i.prob <= 1 &&
      (!options?.length || (typeof i.prediction === "string" && options.includes(i.prediction)))
    ) {
      // a picked-label probability with no distribution (the local runners)
      calibration.push({ prob: i.prob, correct: i.correct });
    }
  }

  return {
    run_id: meta.run_id,
    deployment: meta.deployment,
    model_version: meta.model_version,
    suite: meta.suite,
    suite_version: meta.suite_version,
    status: meta.status,
    source: meta.source,
    started_at: meta.started_at,
    where: {
      kind: meta.where.kind,
      provider: meta.where.kind === "hosted" ? meta.where.provider : undefined,
      endpoint: meta.where.kind === "hosted" ? meta.where.endpoint : undefined,
      machine: meta.where.kind === "local" ? meta.where.machine : undefined,
    },
    items: items.length,
    correct: effectiveCorrect,
    accuracy,
    cost_usd: items.reduce((sum, i) => sum + (i.cost_usd ?? 0), 0) || meta.totals.cost_usd,
    errors: items.filter((i) => typeof i.error === "string").length,
    p50_ms: percentile(latencies, 50) ?? meta.totals.p50_ms ?? null,
    p95_ms: percentile(latencies, 95) ?? meta.totals.p95_ms ?? null,
    brier:
      brierScores.length > 0
        ? brierScores.reduce((sum, b) => sum + b, 0) / brierScores.length
        : null,
    ece: expectedCalibrationError(calibration),
    ...((NER_SUITES as readonly string[]).includes(meta.suite)
      ? { ner: nerMetrics(meta, items, suite) }
      : {}),
    ...(meta.suite.startsWith("typed-extract/") && items.length
      ? { fields: sumFields(items.map((i) => scoreFields(i.prediction, i.gold))) }
      : {}),
    ...(meta.suite === "decision/contrast-v2" ? { pairs: pairScore(items) } : {}),
    ...(/^decision\/(speech-)?languages-v2$/.test(meta.suite)
      ? { languages: languageScore(items) }
      : {}),
    v0_rank:
      typeof (meta as { v0_rank?: unknown }).v0_rank === "number"
        ? ((meta as { v0_rank?: number }).v0_rank ?? null)
        : null,
    v0_per_question:
      typeof (meta as { v0_per_question?: unknown }).v0_per_question === "number"
        ? ((meta as { v0_per_question?: number }).v0_per_question ?? null)
        : null,
    v0_tiers: (meta as { v0_tier_rates?: Record<string, number> }).v0_tier_rates ?? null,
    v0_cells:
      (meta as { v0_cells?: { name?: string; cls_s?: string; ner_s?: string } }).v0_cells ?? null,
    v0_cost: (meta as { v0_cost?: RunAggregate["v0_cost"] }).v0_cost ?? null,
    per_language: [...byLang.entries()]
      .sort(([a], [b]) => a.localeCompare(b))
      .map(([lang, agg]) => ({
        lang,
        items: agg.items,
        correct: agg.scored > 0 ? Math.round(agg.correct) : null,
        accuracy: agg.scored > 0 ? agg.correct / agg.scored : null,
      })),
  };
}
