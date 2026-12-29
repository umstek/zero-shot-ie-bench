import type { Run } from "../types";
import { measuredPerItem } from "./cost";
import type { V2Row } from "./v2";

// What people want a model for. Each job says how a row is scored, and the home
// page, the finder and the result tables all rank by that same score.

export const PLACES = [
  { id: "cloud", place: "hosted", title: "Cloud" },
  { id: "gpu", place: "colab-l4", title: "GPU" },
  { id: "laptop", place: "seoul", title: "Laptop" },
] as const;
export type PlaceId = (typeof PLACES)[number]["id"];
export type At = PlaceId | "all";

export interface Row extends V2Row {
  at: PlaceId;
}

export interface Score {
  /** 0 to 1; the ranking */
  value: number;
  /** questions, or whole texts, that are right: what a lead is counted in */
  right: number;
  of: number;
  /** how the score is shown */
  text: string;
  /** speed and price come from this run */
  run: Run;
}

const counted = (run?: Run): Score | null =>
  run?.status === "ok" && run.items > 0
    ? {
        value: (run.correct ?? 0) / run.items,
        right: run.correct ?? 0,
        of: run.items,
        text: `${run.correct ?? 0} of ${run.items}`,
        run,
      }
    : null;

const spans = (run?: Run): Score | null => {
  const f1 = run?.ner?.status === "scored" ? run.ner.strict.f1 : null;
  if (!run || f1 == null) return null;
  return {
    value: f1,
    right: run.correct ?? 0,
    of: run.items,
    text: `${(f1 * 100).toFixed(1)}%`,
    run,
  };
};

const part = (run: Run | undefined, n?: { correct: number; total: number }): Score | null =>
  run?.status === "ok" && n && n.total > 0
    ? {
        value: n.correct / n.total,
        right: n.correct,
        of: n.total,
        text: `${n.correct} of ${n.total}`,
        run,
      }
    : null;

/** Main and harder questions together. A row without both has no comparable score. */
function text({ main, hard }: V2Row): Score | null {
  const [a, b] = [counted(main), counted(hard)];
  if (!a || !b) return null;
  const [right, of] = [a.right + b.right, a.of + b.of];
  return { value: right / of, right, of, text: `${right} of ${of}`, run: a.run };
}

export const JOBS = [
  {
    id: "text",
    headline: "Best zero-shot text classification models",
    suites: ["decision/mixed-v2", "decision/hard-v2", "decision/contrast-v2"],
    title: "Pick a label for a text",
    short: "Text",
    hint: "Is this review happy? Which team should get this ticket?",
    measure: "accuracy",
    score: text,
    has: (r: V2Row) => !!(r.main || r.hard),
  },
  {
    id: "languages",
    headline: "Best zero-shot models for other languages",
    suites: ["decision/languages-v2"],
    title: "Read other languages",
    short: "Other languages",
    hint: "Texts in nine languages, from Spanish to Sinhala.",
    measure: "accuracy",
    score: (r: V2Row) => part(r.languages, r.languages?.languages?.read),
    has: (r: V2Row) => !!r.languages,
  },
  {
    id: "pictures",
    headline: "Best zero-shot models for pictures",
    suites: ["decision/image-v2", "decision/image-hard-v2"],
    title: "Understand pictures",
    short: "Pictures",
    hint: "Read a clock, follow a line, add up an order.",
    measure: "accuracy",
    score: (r: V2Row) => counted(r.imageHard),
    has: (r: V2Row) => !!(r.image || r.imageHard),
  },
  {
    id: "sound",
    headline: "Best zero-shot models for sound",
    suites: ["decision/audio-v2", "decision/speech-languages-v2"],
    title: "Understand sound",
    short: "Sound",
    hint: "Speech and other sounds.",
    measure: "accuracy",
    score: (r: V2Row) => counted(r.audio),
    has: (r: V2Row) => !!(r.audio || r.spoken),
  },
  {
    id: "video",
    headline: "Best zero-shot models for video",
    suites: ["decision/video-v2"],
    title: "Understand video",
    short: "Video",
    hint: "Short clips, some of them with sound.",
    measure: "accuracy",
    score: (r: V2Row) => counted(r.video),
    has: (r: V2Row) => !!r.video,
  },
  {
    id: "names",
    headline: "Best zero-shot NER models for finding names",
    suites: ["ner/spans-v2"],
    title: "Find names",
    short: "Names",
    hint: "People, companies, products and places in a text.",
    measure: "strict F1",
    score: (r: V2Row) => spans(r.spans),
    has: (r: V2Row) => !!r.spans,
  },
  {
    id: "details",
    headline: "Best NER models for delivery details",
    suites: ["ner/records-v2"],
    title: "Find delivery details",
    short: "Deliveries",
    hint: "Tracking codes, cities, dates, times and rooms.",
    measure: "strict F1",
    score: (r: V2Row) => spans(r.records),
    has: (r: V2Row) => !!r.records,
  },
  {
    id: "fields",
    headline: "Best models for reading invoice fields",
    suites: ["typed-extract/fields-v2"],
    title: "Read invoice fields",
    short: "Invoice fields",
    hint: "Invoice number, due date and total.",
    measure: "fields right",
    score: (r: V2Row) => part(r.fields, r.fields?.fields),
    has: (r: V2Row) => !!r.fields,
  },
] as const satisfies readonly {
  id: string;
  /** the page heading: what one would search for */
  headline: string;
  suites: readonly string[];
  title: string;
  short: string;
  hint: string;
  measure: string;
  score: (r: V2Row) => Score | null;
  has: (r: V2Row) => boolean;
}[];

export type Job = (typeof JOBS)[number];
export type JobId = Job["id"];

/** Display name without the part that only says where it runs. */
export const shortName = (display: string) =>
  display.replace(/ \((OpenRouter[^)]*|Ollaya|Fastino|local)\)$/, "");

export interface Entry {
  row: Row;
  score: Score;
  /** ms; null when not measured */
  time: number | null;
  /** dollars per 1,000 questions; null when the provider reported no charge */
  price: number | null;
}

const last = (n: number | null) => n ?? Number.POSITIVE_INFINITY;

/** Models one can use today, best first. Equal scores go by speed. */
export function ranked(rows: Row[], job: Job): Entry[] {
  return rows
    .flatMap((row) => {
      const score = row.deployment.status === "active" ? job.score(row) : null;
      if (!score) return [];
      const perItem = row.at === "cloud" ? measuredPerItem(score.run) : null;
      return [{ row, score, time: score.run.p50_ms, price: perItem && perItem * 1000 }];
    })
    .sort((a, b) => b.score.value - a.score.value || last(a.time) - last(b.time));
}

/** Below this many more right answers, a lead can be luck (sign test, 5%). */
export const CLEAR = 6;

export interface Standing {
  /** everyone with the best score, fastest first */
  top: Entry[];
  /** everyone with the second best score */
  next: Entry[];
  lead: "tie" | "small" | "clear" | "alone";
}

export function standing(entries: Entry[]): Standing | null {
  const best = entries[0];
  if (!best) return null;
  const top = entries.filter((e) => e.score.value === best.score.value);
  const second = entries[top.length];
  const next = second ? entries.filter((e) => e.score.value === second.score.value) : [];
  const lead =
    top.length > 1
      ? "tie"
      : !second
        ? "alone"
        : best.score.right - second.score.right >= CLEAR
          ? "clear"
          : "small";
  return { top, next, lead };
}

/** "Good enough" keeps models with at least this share of the best score. */
export const NEAR = 0.9;
export const near = (entries: Entry[], best = entries[0]?.score.value ?? 0) =>
  entries.filter((e) => e.score.value >= NEAR * best);

export type By = "right" | "speed" | "price";

/** The best three for what matters most. Speed and price only rank models that are good enough. */
export function pick(entries: Entry[], by: By): Entry[] {
  if (by === "right") return entries.slice(0, 3);
  const cost = (e: Entry) => (by === "speed" ? e.time : e.price);
  return near(entries)
    .filter((e) => cost(e) != null)
    .sort((a, b) => last(cost(a)) - last(cost(b)))
    .slice(0, 3);
}

export interface Hosting {
  verdict: "none" | "yes" | "close" | "maybe-not" | "no";
  cloud?: Entry;
  /** the best self-hosted model */
  own?: Entry;
  /** the fastest laptop model that is good enough next to the cloud */
  laptop?: Entry;
  /** the cheapest cloud model that is good enough */
  cheapest?: Entry;
}

/** Is running it yourself good enough for this job? */
export function hosting(rows: Row[], job: Job): Hosting {
  const all = ranked(rows, job);
  const at = (...places: PlaceId[]) => all.filter((e) => places.includes(e.row.at));
  const cloud = at("cloud")[0];
  const own = at("gpu", "laptop")[0];
  if (!own || !cloud) return { verdict: "none", cloud, own };
  const isNear = own.score.value >= NEAR * cloud.score.value;
  const clear = cloud.score.right - own.score.right >= CLEAR;
  return {
    verdict: isNear ? (clear ? "close" : "yes") : clear ? "no" : "maybe-not",
    cloud,
    own,
    laptop: near(at("laptop"), cloud.score.value).sort((a, b) => last(a.time) - last(b.time))[0],
    cheapest: pick(at("cloud"), "price")[0],
  };
}
