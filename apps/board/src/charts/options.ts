import type { EChartsCoreOption } from "echarts/core";
import { measuredPerItem } from "../lib/cost";
import { fmtCostPer1k, fmtDate, fmtMs, fmtPct, platformOf } from "../lib/format";
import { langLabel, orderLangs } from "../lib/languages";
import { latestMixedPoolRun } from "../lib/latest";
import type { V2Row } from "../lib/v2";
import type {
  Deployment,
  DeploymentKind,
  NerMetrics,
  Run,
  RunWithTrack,
  SpectrumItem,
} from "../types";

// Pure option builders — no echarts imports beyond types, so the chart modules
// stay in echart.tsx and tree-shaking has a single registration point.

interface HistoryPoint {
  value: [number, number];
  modelVersion: string;
  runId: string;
  suite: string;
}

interface SeriesPoint {
  seriesName?: string;
  value?: [number, number];
  data?: Partial<HistoryPoint>;
}

/** Accuracy (0–100) over time, with version markers. One series per deployment, suite and
 *  place, because scores from different questions do not make a trend. */
export function historyLineOption(
  runs: RunWithTrack[],
  deployments: Deployment[],
): EChartsCoreOption {
  const byDep = new Map<string, RunWithTrack[]>();
  for (const run of runs) {
    if (run.status !== "ok") continue;
    const place = run.where.kind === "local" ? run.where.machine : "cloud";
    const key = [run.deployment, run.suite, place].join(" · ");
    const list = byDep.get(key);
    if (list) list.push(run);
    else byDep.set(key, [run]);
  }
  const display = new Map(deployments.map((d): [string, string] => [d.deployment_id, d.display]));

  const series = [...byDep.entries()].map(([key, depRuns]) => {
    const sorted = [...depRuns].sort((a, b) => Date.parse(a.started_at) - Date.parse(b.started_at));
    const points: HistoryPoint[] = [];
    const versions = new Set<string>();
    for (const run of sorted) {
      if (run.accuracy == null) continue;
      versions.add(run.model_version);
      points.push({
        value: [Date.parse(run.started_at), Math.round(run.accuracy * 1000) / 10],
        modelVersion: run.model_version,
        runId: run.run_id,
        suite: run.suite,
      });
    }
    const bounds = [...points].sort((a, b) => a.value[0] - b.value[0]);
    const markers: { coord: [number, number]; name: string }[] = [];
    for (let i = 1; i < bounds.length; i++) {
      const prev = bounds[i - 1];
      const curr = bounds[i];
      if (prev && curr && prev.modelVersion !== curr.modelVersion) {
        markers.push({ coord: curr.value, name: curr.modelVersion });
      }
    }
    return {
      name: key.replace(/^[^ ]+/, (id) => display.get(id) ?? id),
      type: "line" as const,
      symbolSize: 8,
      connectNulls: true,
      data: points,
      markPoint:
        versions.size > 1
          ? {
              symbol: "diamond",
              symbolSize: 12,
              itemStyle: { color: "#d97706" },
              label: {
                position: "top" as const,
                fontSize: 10,
                formatter: (p: { name?: string }) => p.name ?? "",
              },
              data: markers,
            }
          : undefined,
    };
  });

  return {
    tooltip: {
      trigger: "axis",
      formatter: (params: unknown) => {
        const list = (Array.isArray(params) ? params : [params]) as SeriesPoint[];
        return list
          .filter((p) => p.value != null)
          .map((p) => {
            const ts = p.value?.[0] ?? 0;
            const acc = p.value?.[1] ?? 0;
            return [
              `${p.seriesName ?? ""} · ${fmtDate(new Date(ts).toISOString())}`,
              `${fmtPct(acc / 100)} · ${p.data?.modelVersion ?? ""}`,
              `${p.data?.suite ?? ""} · run ${p.data?.runId ?? ""}`,
            ].join("<br/>");
          })
          .join("<br/><br/>");
      },
    },
    legend: { top: 0, type: "scroll" },
    grid: { left: 44, right: 24, top: 40, bottom: 56 },
    xAxis: {
      type: "time",
      axisLabel: { formatter: (v: number) => fmtDate(new Date(v).toISOString()) },
    },
    yAxis: { type: "value", min: 0, max: 100, axisLabel: { formatter: "{value}%" } },
    series,
  };
}

/** per_language × runs heatmap: one row per run, one column per language. */
export function languageHeatmapOption(
  runs: RunWithTrack[],
  deployments: Deployment[],
): EChartsCoreOption {
  const usable = runs
    .filter((r) => (r.per_language ?? []).some((p) => p.accuracy != null))
    .sort((a, b) => Date.parse(b.started_at) - Date.parse(a.started_at)); // newest first
  const display = new Map(deployments.map((d): [string, string] => [d.deployment_id, d.display]));

  const present = new Set<string>();
  for (const run of usable) {
    for (const pl of run.per_language ?? []) {
      if (pl.accuracy != null) present.add(pl.lang);
    }
  }
  const langs = orderLangs(present);
  const rows = usable.map(
    (r) =>
      `${display.get(r.deployment) ?? r.deployment} · ${fmtDate(r.started_at)}${
        r.track === "ner" ? " (ner)" : ""
      }`,
  );

  const cells: [number, number, number][] = [];
  for (let y = 0; y < usable.length; y++) {
    const run = usable[y];
    if (!run) continue;
    for (let x = 0; x < langs.length; x++) {
      const lang = langs[x];
      const pl = (run.per_language ?? []).find((p) => p.lang === lang);
      if (lang && pl?.accuracy != null) {
        cells.push([x, y, Math.round(pl.accuracy * 1000) / 10]);
      }
    }
  }

  return {
    tooltip: {
      formatter: (params: unknown) => {
        const p = params as { value?: [number, number, number] };
        const v = p.value;
        if (!v) return "";
        const run = usable[v[1]];
        const lang = langs[v[0]];
        if (!run || !lang) return "";
        const pl = (run.per_language ?? []).find((x) => x.lang === lang);
        return `${run.run_id}<br/>${langLabel(lang)}: ${fmtPct(pl?.accuracy)} (${pl?.correct ?? "?"}/${
          pl?.items ?? "?"
        } items)`;
      },
    },
    grid: { left: 220, right: 110, top: 10, bottom: 24 },
    xAxis: { type: "category", data: langs.map(langLabel), splitArea: { show: true } },
    yAxis: { type: "category", data: rows, splitArea: { show: true }, inverse: true },
    visualMap: {
      min: 0,
      max: 100,
      calculable: false,
      orient: "vertical",
      right: 8,
      top: "center",
      text: ["100%", "0%"],
      inRange: { color: ["#f8fafc", "#bfdbfe", "#3b82f6", "#1d4ed8"] },
    },
    series: [
      {
        type: "heatmap" as const,
        data: cells,
        label: {
          show: true,
          formatter: (p: unknown) => {
            const q = p as { value?: [number, number, number] };
            return q.value ? `${q.value[2]}%` : "";
          },
        },
      },
    ],
  };
}

/** Language-support heatmap: one row per deployment — its latest scored
 *  multilingual-pool run — one column per language, rows sorted by mean
 *  per-language accuracy. Blank cells were not measured in that run. */
export function languageSupportOption(
  latest: Map<string, RunWithTrack>,
  deployments: Deployment[],
): EChartsCoreOption {
  const byId = new Map(deployments.map((d): [string, Deployment] => [d.deployment_id, d]));
  const rows = [...latest.values()]
    .map((run) => {
      const dep = byId.get(run.deployment);
      const measured = (run.per_language ?? []).filter((p) => p.accuracy != null);
      const mean =
        measured.length === 0
          ? null
          : measured.reduce((sum, p) => sum + (p.accuracy ?? 0), 0) / measured.length;
      return { run, display: dep?.display ?? run.deployment, mean };
    })
    .filter((r) => r.mean != null)
    .sort((a, b) => (b.mean ?? 0) - (a.mean ?? 0) || a.display.localeCompare(b.display));

  const present = new Set<string>();
  for (const { run } of rows) {
    for (const pl of run.per_language ?? []) {
      if (pl.accuracy != null) present.add(pl.lang);
    }
  }
  const langs = orderLangs(present);

  const cells: [number, number, number][] = [];
  for (let y = 0; y < rows.length; y++) {
    const row = rows[y];
    if (!row) continue;
    for (let x = 0; x < langs.length; x++) {
      const lang = langs[x];
      const pl = (row.run.per_language ?? []).find((p) => p.lang === lang);
      if (lang && pl?.accuracy != null) {
        cells.push([x, y, Math.round(pl.accuracy * 1000) / 10]);
      }
    }
  }

  return {
    tooltip: {
      formatter: (params: unknown) => {
        const p = params as { value?: [number, number, number] };
        const v = p.value;
        if (!v) return "";
        const row = rows[v[1]];
        const lang = langs[v[0]];
        if (!row || !lang) return "";
        const pl = (row.run.per_language ?? []).find((x) => x.lang === lang);
        return [
          row.display,
          `${langLabel(lang)}: ${fmtPct(pl?.accuracy)} (${pl?.correct ?? "?"}/${pl?.items ?? "?"} items)`,
          `${row.run.suite} · ${fmtDate(row.run.started_at)}`,
        ].join("<br/>");
      },
    },
    grid: { left: 220, right: 110, top: 10, bottom: 24 },
    xAxis: { type: "category", data: langs.map(langLabel), splitArea: { show: true } },
    yAxis: {
      type: "category",
      data: rows.map((r) => r.display),
      splitArea: { show: true },
      inverse: true,
      axisLabel: { fontSize: 11 },
    },
    visualMap: {
      min: 0,
      max: 100,
      calculable: false,
      orient: "vertical",
      right: 8,
      top: "center",
      text: ["100%", "0%"],
      inRange: { color: ["#f8fafc", "#bfdbfe", "#3b82f6", "#1d4ed8"] },
    },
    series: [
      {
        type: "heatmap" as const,
        data: cells,
        // colors only — the percentage, counts and run date live in the
        // tooltip, which lets the rows run at a fraction of the height
        itemStyle: { borderColor: "#ffffff", borderWidth: 0.5 },
      },
    ],
  };
}

// NER: strict micro-F1 ranked bar over the canonical ner/graded-pool run.

/** One deployment on the NER view. */
export interface NerEntry {
  display: string;
  platform: string;
  kind: DeploymentKind;
  /** document exact match, 0–1 — never plotted as span F1 */
  exact: number | null;
  /** absent when the lake emitted no span block */
  ner?: NerMetrics;
  documents: number;
  p50Ms: number | null;
  suite: string;
  startedAt: string;
}

/** Strict span micro-F1, 0–1; null when the run has no eligible score. */
export function nerSpanF1(entry: NerEntry): number | null {
  return entry.ner?.status === "scored" ? entry.ner.strict.f1 : null;
}

/** Highest strict span F1 first, then the entries without one by name. */
export function compareNerEntries(a: NerEntry, b: NerEntry): number {
  return (nerSpanF1(b) ?? -1) - (nerSpanF1(a) ?? -1) || a.display.localeCompare(b.display);
}

/** Strict micro-F1 horizontal bar over the eligible entries, highest first,
 *  with tooltip provenance. */
export function nerF1BarOption(entries: NerEntry[]): EChartsCoreOption {
  const sorted = entries.filter((e) => nerSpanF1(e) != null).sort(compareNerEntries);
  return {
    tooltip: {
      trigger: "item",
      formatter: (params: unknown) => {
        const p = params as { dataIndex?: number };
        const e = p.dataIndex != null ? sorted[p.dataIndex] : undefined;
        if (!e) return "";
        return [
          `${e.display} · ${e.platform}`,
          `strict span micro-F1 ${fmtPct(nerSpanF1(e))} · p50 ${fmtMs(e.p50Ms)}`,
          `${e.suite} · ${fmtDate(e.startedAt)}`,
        ].join("<br/>");
      },
    },
    grid: { left: 220, right: 56, top: 10, bottom: 28 },
    xAxis: { type: "value", min: 0, max: 100, axisLabel: { formatter: "{value}%" } },
    yAxis: {
      type: "category",
      data: sorted.map((e) => e.display),
      inverse: true,
      axisLabel: { fontSize: 11 },
    },
    series: [
      {
        type: "bar" as const,
        data: sorted.map((e) => Math.round((nerSpanF1(e) ?? 0) * 1000) / 10),
        label: { show: true, position: "right" as const, formatter: "{c}%" },
        itemStyle: { color: "#3b82f6" },
        barMaxWidth: 22,
      },
    ],
  };
}

/** Generic ranked horizontal bar over compare points (accuracy, latency…).
 *  Null values drop out; `top` caps the list, highest/lowest first. */
export function rankedBarOption(
  points: ComparePoint[],
  opts: {
    value: (p: ComparePoint) => number | null;
    label: string;
    higherFirst: boolean;
    format: (v: number) => string;
    top?: number;
  },
): EChartsCoreOption {
  const rows = points
    .map((p) => ({ p, v: opts.value(p) }))
    .filter((r): r is { p: ComparePoint; v: number } => r.v != null)
    .sort(
      (a, b) =>
        (opts.higherFirst ? b.v - a.v : a.v - b.v) || a.p.display.localeCompare(b.p.display),
    )
    .slice(0, opts.top ?? points.length);
  return {
    tooltip: {
      trigger: "item",
      formatter: (params: unknown) => {
        const q = params as { dataIndex?: number };
        const r = q.dataIndex != null ? rows[q.dataIndex] : undefined;
        if (!r) return "";
        return [
          `${r.p.display} · ${r.p.platform}`,
          `${opts.label} ${opts.format(r.v)} · accuracy ${fmtPct(r.p.accuracy)}`,
          `${r.p.suite} · ${fmtDate(r.p.startedAt)}`,
        ].join("<br/>");
      },
    },
    grid: { left: 220, right: 64, top: 10, bottom: 28 },
    xAxis: { type: "value", axisLabel: { formatter: (v: number) => opts.format(v) } },
    yAxis: {
      type: "category",
      data: rows.map((r) => r.p.display),
      inverse: true,
      axisLabel: { fontSize: 10 },
    },
    series: [
      {
        type: "bar" as const,
        data: rows.map((r) => r.v),
        label: {
          show: true,
          position: "right" as const,
          formatter: (p: unknown) => opts.format((p as { value: number }).value),
        },
        itemStyle: { color: "#3b82f6" },
        barMaxWidth: 14,
      },
    ],
  };
}

/** Per-item difficulty over the canonical mixed-pool runs, hardest first:
 *  the share of answering systems each item stumped. Bars stay one color —
 *  position is the signal, and the axis already encodes it. */
export function spectrumBarOption(items: SpectrumItem[]): EChartsCoreOption {
  const rows = items
    .filter((i): i is SpectrumItem & { accuracy: number } => i.accuracy != null)
    .sort((a, b) => a.accuracy - b.accuracy || a.item_id.localeCompare(b.item_id));
  return {
    tooltip: {
      trigger: "item",
      formatter: (params: unknown) => {
        const q = params as { dataIndex?: number };
        const r = q.dataIndex != null ? rows[q.dataIndex] : undefined;
        if (!r) return "";
        return [
          `${r.item_id} · ${r.lang}`,
          `correct for ${fmtPct(r.accuracy)} of systems (${r.correct}/${r.attempts})`,
        ].join("<br/>");
      },
    },
    grid: { left: 70, right: 56, top: 10, bottom: 28 },
    xAxis: { type: "value", min: 0, max: 100, axisLabel: { formatter: "{value}%" } },
    yAxis: {
      type: "category",
      data: rows.map((r) => r.item_id),
      inverse: true,
      axisLabel: { fontSize: 10 },
    },
    series: [
      {
        type: "bar" as const,
        data: rows.map((r) => Math.round(r.accuracy * 1000) / 10),
        label: { show: true, position: "right" as const, formatter: "{c}%" },
        itemStyle: { color: "#3b82f6" },
        barMaxWidth: 14,
      },
    ],
  };
}

/** $ per 1k (log) vs p50 (log) — hosted deployments with measured spend and a
 *  measured p50. The frontier marks systems no other is both cheaper and
 *  faster than. */
export function costSpeedScatterOption(points: ComparePoint[]): EChartsCoreOption {
  const usable = points.filter((p) => p.perItem != null && p.p50Ms != null);
  const cost1k = (p: ComparePoint) => (p.perItem ?? 0) * 1000;
  const data = scatterData(usable, cost1k).map((d, i) => ({
    ...d,
    value: [d.value[0], usable[i]?.p50Ms ?? 0] as [number, number],
  }));
  const sorted = [...usable].sort(
    (a, b) => cost1k(a) - cost1k(b) || (a.p50Ms ?? 0) - (b.p50Ms ?? 0),
  );
  const frontier: ComparePoint[] = [];
  let bestMs = Number.POSITIVE_INFINITY;
  for (const p of sorted) {
    if ((p.p50Ms ?? Number.POSITIVE_INFINITY) < bestMs) {
      frontier.push(p);
      bestMs = p.p50Ms ?? Number.POSITIVE_INFINITY;
    }
  }
  const frontierData = scatterData(frontier, cost1k).map((d, i) => ({
    ...d,
    value: [d.value[0], frontier[i]?.p50Ms ?? 0] as [number, number],
  }));
  return {
    tooltip: {
      trigger: "item",
      formatter: (params: unknown) => {
        const p = params as ScatterDatum;
        if (!p.data) return "";
        return [
          `${p.data.display ?? ""} · ${p.data.platform ?? ""}`,
          `${fmtCostPer1k(p.data.perItem ?? 0)} · p50 ${fmtMs(p.data.p50Ms)} · accuracy ${fmtPct(
            p.data.accuracy,
          )}`,
          `${p.data.suite ?? ""} · ${fmtDate(p.data.startedAt ?? "")}`,
        ].join("<br/>");
      },
    },
    legend: { top: 0 },
    grid: { left: 44, right: 24, top: 40, bottom: 62 },
    xAxis: {
      type: "log",
      name: "$ per 1k items (log scale)",
      nameLocation: "middle",
      nameGap: 32,
      axisLabel: { formatter: (v: number) => `$${v < 0.01 ? v.toFixed(4) : v.toFixed(2)}` },
    },
    yAxis: {
      type: "log",
      name: "p50 (log)",
      axisLabel: { formatter: (v: number) => fmtMs(v) },
    },
    series: [
      { name: "hosted", type: "scatter" as const, symbolSize: 10, data },
      {
        name: "Pareto frontier",
        type: "line" as const,
        symbolSize: 6,
        lineStyle: { type: "dashed" as const, width: 1.5, color: "#64748b" },
        itemStyle: { color: "#64748b" },
        data: frontierData,
      },
    ],
  };
}

// Compare scatters: one point per deployment over its latest usable decision
// run, hosted/local split for the speed chart, measured spend only for price.

/** One plotted deployment — shared by both compare charts. */
export interface ComparePoint {
  deployment: string;
  display: string;
  /** provider (hosted) or runner (local) */
  platform: string;
  kind: DeploymentKind;
  /** 0–1 */
  accuracy: number;
  /** run cost ÷ items (v0 bookkeeping figure when present) */
  perItem: number | null;
  p50Ms: number | null;
  /** provenance, shown in tooltips so every number is self-describing */
  suite: string;
  startedAt: string;
}

interface ScatterPoint {
  value: [number, number];
  display: string;
  platform: string;
  accuracy: number;
  perItem: number | null;
  p50Ms: number | null;
  suite: string;
  startedAt: string;
}

interface ScatterDatum {
  seriesName?: string;
  value?: [number, number];
  data?: Partial<ScatterPoint>;
}

function toPoint(dep: Deployment, run: Run): ComparePoint {
  return {
    deployment: dep.deployment_id,
    display: dep.display,
    platform: platformOf(dep),
    kind: dep.kind,
    accuracy: run.accuracy ?? 0,
    perItem: measuredPerItem(run),
    p50Ms: run.p50_ms,
    suite: run.suite,
    startedAt: run.started_at,
  };
}

/** Speed vs accuracy points: every deployment whose canonical mixed-pool run
 *  also has a measured p50 (a log x-axis cannot place the rest). */
export function speedPoints(runs: RunWithTrack[], deployments: Deployment[]): ComparePoint[] {
  const byId = new Map(deployments.map((d): [string, Deployment] => [d.deployment_id, d]));
  const points: ComparePoint[] = [];
  for (const [depId, run] of latestMixedPoolRun(runs)) {
    const dep = byId.get(depId);
    if (!dep || run.p50_ms == null) continue;
    points.push(toPoint(dep, run));
  }
  return points.sort((a, b) => a.display.localeCompare(b.display));
}

/** Price vs accuracy points: hosted deployments whose canonical mixed-pool run
 *  carries measured positive spend only (free-tier/unpriced never rank on
 *  price — same rule as the cheapest ≥90% pick). */
export function pricePoints(runs: RunWithTrack[], deployments: Deployment[]): ComparePoint[] {
  const byId = new Map(deployments.map((d): [string, Deployment] => [d.deployment_id, d]));
  const points: ComparePoint[] = [];
  for (const [depId, run] of latestMixedPoolRun(runs)) {
    const dep = byId.get(depId);
    if (dep?.kind !== "hosted" || measuredPerItem(run) == null) continue;
    points.push(toPoint(dep, run));
  }
  return points.sort((a, b) => a.display.localeCompare(b.display));
}

function scatterData(points: ComparePoint[], x: (p: ComparePoint) => number): ScatterPoint[] {
  const data: ScatterPoint[] = [];
  for (const p of points) {
    data.push({
      value: [x(p), Math.round(p.accuracy * 1000) / 10],
      display: p.display,
      platform: p.platform,
      accuracy: p.accuracy,
      perItem: p.perItem,
      p50Ms: p.p50Ms,
      suite: p.suite,
      startedAt: p.startedAt,
    });
  }
  return data;
}

/** Non-dominated points: no other point is both lower on x (faster / cheaper)
 *  and at least as accurate. Sorted by x ascending with accuracy strictly
 *  rising along the line — the best-available trade-off staircase. */
export function paretoFrontier(
  points: ComparePoint[],
  x: (p: ComparePoint) => number,
): ComparePoint[] {
  const sorted = [...points].sort((a, b) => x(a) - x(b) || b.accuracy - a.accuracy);
  const frontier: ComparePoint[] = [];
  let best = Number.NEGATIVE_INFINITY;
  for (const p of sorted) {
    if (p.accuracy > best) {
      frontier.push(p);
      best = p.accuracy;
    }
  }
  return frontier;
}

/** The dashed frontier line drawn over a compare scatter. */
function frontierSeries(points: ComparePoint[], x: (p: ComparePoint) => number) {
  return {
    name: "Pareto frontier",
    type: "line" as const,
    symbolSize: 6,
    lineStyle: { type: "dashed" as const, width: 1.5, color: "#64748b" },
    itemStyle: { color: "#64748b" },
    data: scatterData(paretoFrontier(points, x), x),
  };
}

/** p50 latency (log ms) vs accuracy, one series per deployment kind. */
export function speedScatterOption(points: ComparePoint[]): EChartsCoreOption {
  const data = (kind: DeploymentKind) =>
    scatterData(
      points.filter((p) => p.kind === kind && p.p50Ms != null),
      (p) => p.p50Ms ?? 0,
    );
  return {
    tooltip: {
      trigger: "item",
      formatter: (params: unknown) => {
        const p = params as ScatterDatum;
        if (!p.data) return "";
        return [
          `${p.data.display ?? ""} · ${p.data.platform ?? ""}`,
          `accuracy ${fmtPct((p.value?.[1] ?? 0) / 100)} · p50 ${fmtMs(p.data.p50Ms)}`,
          `${p.data.suite ?? ""} · ${fmtDate(p.data.startedAt ?? "")}`,
        ].join("<br/>");
      },
    },
    legend: { top: 0 },
    grid: { left: 44, right: 24, top: 40, bottom: 62 },
    xAxis: {
      type: "log",
      name: "p50 latency (log scale)",
      nameLocation: "middle",
      nameGap: 32,
      axisLabel: { formatter: (v: number) => fmtMs(v) },
    },
    yAxis: { type: "value", min: 0, max: 100, axisLabel: { formatter: "{value}%" } },
    series: [
      { name: "hosted", type: "scatter" as const, symbolSize: 10, data: data("hosted") },
      { name: "local", type: "scatter" as const, symbolSize: 10, data: data("local") },
      frontierSeries(points, (p) => p.p50Ms ?? 0),
    ],
  };
}

/** $ per 1k items (log) vs accuracy, measured spend only — a single hosted
 *  series (local runs carry no metered cost). */
export function priceScatterOption(points: ComparePoint[]): EChartsCoreOption {
  const usable = points.filter((p) => p.perItem != null);
  const data = scatterData(usable, (p) => (p.perItem ?? 0) * 1000);
  return {
    tooltip: {
      trigger: "item",
      formatter: (params: unknown) => {
        const p = params as ScatterDatum;
        if (!p.data) return "";
        return [
          `${p.data.display ?? ""} · ${p.data.platform ?? ""}`,
          `${fmtCostPer1k(p.data.perItem ?? 0)} · accuracy ${fmtPct((p.value?.[1] ?? 0) / 100)}`,
          `${p.data.suite ?? ""} · ${fmtDate(p.data.startedAt ?? "")}`,
        ].join("<br/>");
      },
    },
    legend: { top: 0 },
    grid: { left: 44, right: 24, top: 40, bottom: 62 },
    xAxis: {
      type: "log",
      name: "$ per 1k items (log scale)",
      nameLocation: "middle",
      nameGap: 32,
      axisLabel: {
        formatter: (v: number) => `$${v < 0.01 ? v.toFixed(4) : v.toFixed(2)}`,
      },
    },
    yAxis: { type: "value", min: 0, max: 100, axisLabel: { formatter: "{value}%" } },
    series: [
      { name: "hosted", type: "scatter" as const, symbolSize: 10, data },
      frontierSeries(usable, (p) => (p.perItem ?? 0) * 1000),
    ],
  };
}

/** One point per v2 row: right answers over the main and harder questions
 *  together. Where a place ran the harder set, a row without it is left out,
 *  because its score would come from easier questions. */
export function v2Points(rows: V2Row[]): ComparePoint[] {
  const both = rows.some((r) => r.hard);
  return rows.flatMap(({ deployment, main, hard }) => {
    if (!main || (both && !hard)) return [];
    // an unfinished run would put a model lower than it is
    if (main.status !== "ok" || (hard && hard.status !== "ok")) return [];
    const correct = (main.correct ?? 0) + (hard?.correct ?? 0);
    const items = main.items + (hard?.items ?? 0);
    const suite = hard ? `${main.suite} + ${hard.suite}` : main.suite;
    // Speed and price come from the main run, as in the table.
    return [{ ...toPoint(deployment, main), accuracy: correct / items, suite }];
  });
}

/** One point per row with a strict F1 on a name-finding set. */
export function v2SpanPoints(rows: V2Row[], set: "spans" | "records"): ComparePoint[] {
  return rows.flatMap((row) => {
    const run = row[set];
    const f1 = run?.ner?.status === "scored" ? run.ner.strict.f1 : null;
    return run && f1 != null ? [{ ...toPoint(row.deployment, run), accuracy: f1 }] : [];
  });
}

/** Speed or price (log) against a v2 score. The best trade-offs are named. */
export function v2ScatterOption(
  points: ComparePoint[],
  by: "speed" | "price",
  measure = "accuracy",
): EChartsCoreOption {
  const speed = by === "speed";
  const x = (p: ComparePoint) => (speed ? (p.p50Ms ?? 0) : (p.perItem ?? 0) * 1000);
  const usable = points.filter((p) => x(p) > 0);
  const best = paretoFrontier(usable, x);
  const lowest = Math.min(1, ...usable.map((p) => p.accuracy));
  // a log axis has too few labels when the values are close together
  const xs = usable.map(x);
  const log = Math.max(...xs) >= 10 * Math.min(...xs);
  const scale = log ? " (log scale)" : "";
  const axisX = (v: number) => (speed ? fmtMs(v) : `$${Number(v.toPrecision(2))}`);
  return {
    tooltip: {
      trigger: "item",
      formatter: (params: unknown) => {
        const d = (params as ScatterDatum).data;
        if (!d) return "";
        return [
          `${d.display ?? ""} · ${d.platform ?? ""}`,
          `${measure} ${fmtPct(d.accuracy)} · p50 ${fmtMs(d.p50Ms)}`,
          ...(d.perItem ? [fmtCostPer1k(d.perItem)] : []),
          `${d.suite ?? ""} · ${fmtDate(d.startedAt ?? "")}`,
        ].join("<br/>");
      },
    },
    legend: { top: 0 },
    grid: { left: 48, right: 40, top: 44, bottom: 62 },
    xAxis: {
      type: log ? "log" : "value",
      name: (speed ? "p50 latency" : "$ per 1k questions") + scale,
      nameLocation: "middle",
      nameGap: 32,
      max: Math.max(...xs) * (log ? 1.3 : 1.1),
      splitLine: { show: false },
      axisLabel: { formatter: axisX, showMaxLabel: false },
    },
    yAxis: {
      type: "value",
      min: Math.floor(lowest * 10) * 10,
      max: 100,
      axisLabel: { formatter: "{value}%" },
      splitLine: { lineStyle: { color: "#e2e8f0" } },
    },
    series: [
      {
        name: "Best trade-offs",
        type: "line" as const,
        step: "end" as const,
        symbol: "none",
        silent: true,
        lineStyle: { type: "dashed" as const, width: 1.5, color: "#64748b" },
        itemStyle: { color: "#64748b" },
        data: scatterData(best, x),
      },
      {
        name: "Models",
        type: "scatter" as const,
        symbolSize: 11,
        itemStyle: { color: "#3b82f6", borderColor: "#ffffff", borderWidth: 1.5 },
        labelLayout: { hideOverlap: true },
        data: scatterData(usable, x).map((d, i) => ({
          ...d,
          label: {
            show: best.includes(usable[i] as ComparePoint),
            // Nothing faster or cheaper is as accurate, so this side is clear.
            position: "left" as const,
            color: "#1a2233",
            fontSize: 11,
            formatter: d.display.replace(/ \([^)]*\)$/, ""),
          },
        })),
      },
    ],
  };
}
