import type { Deployment, RunWithTrack } from "../types";
import { fmtMs } from "./format";
import {
  type Entry,
  JOBS,
  type Job,
  PLACES,
  type PlaceId,
  type Row,
  ranked,
  shortName,
} from "./jobs";
import { v2Rows } from "./v2";

// What the version 2 results say about one model, in plain words. The model
// pages show it, and the page titles and descriptions are made from it.

/** Every version 2 row, one per deployment and place. */
export const allRows = (deployments: Deployment[], runs: RunWithTrack[]): Row[] =>
  PLACES.flatMap(({ id, place }) =>
    v2Rows(deployments, runs, place).map((r) => ({ ...r, at: id })),
  );

/** One name for a model that several providers or programs may run. */
export function modelName(modelId: string, deployments: Deployment[]): string {
  const names = deployments.filter((d) => d.model_id === modelId).map((d) => shortName(d.display));
  return names.sort((a, b) => a.length - b.length || a.localeCompare(b))[0] ?? modelId;
}

export interface Result {
  job: Job;
  at: PlaceId;
  entry: Entry;
  /** 1 is best; equal scores share a place */
  rank: number;
  tied: boolean;
  of: number;
}

const BOARDS = new WeakMap<Row[], { job: Job; at: PlaceId; entries: Entry[] }[]>();
function boards(rows: Row[]) {
  const made =
    BOARDS.get(rows) ??
    PLACES.flatMap(({ id: at }) => {
      const here = rows.filter((r) => r.at === at);
      return JOBS.map((job) => ({ job: job as Job, at, entries: ranked(here, job) }));
    });
  BOARDS.set(rows, made);
  return made;
}

/** The results of a model, best place first. */
export function resultsOf(modelId: string, rows: Row[]): Result[] {
  return boards(rows)
    .flatMap(({ job, at, entries }) =>
      entries
        .filter((e) => e.row.deployment.model_id === modelId)
        .map((entry) => ({
          job,
          at,
          entry,
          rank: 1 + entries.filter((e) => e.score.value > entry.score.value).length,
          tied: entries.filter((e) => e.score.value === entry.score.value).length > 1,
          of: entries.length,
        })),
    )
    .sort((a, b) => a.rank / a.of - b.rank / b.of || b.of - a.of);
}

/** The best result of each job, best job first. */
export function highlights(results: Result[], most = 3): Result[] {
  return results
    .filter((r, i) => results.findIndex((other) => other.job.id === r.job.id) === i)
    .slice(0, most);
}

const WHERE: Record<PlaceId, string> = {
  cloud: "in the cloud",
  gpu: "on a GPU",
  laptop: "on a laptop",
};

const ordinal = (n: number) => {
  const end = new Intl.PluralRules("en", { type: "ordinal" }).select(n);
  return `${n}${{ one: "st", two: "nd", few: "rd" }[end as "one"] ?? "th"}`;
};

export const rankText = ({ rank, tied, of }: Result) =>
  of === 1 ? "only one tested" : `${tied ? "tied for " : ""}${ordinal(rank)} of ${of}`;

/** "Finding names: 94.2% strict F1 on a GPU (1st of 13), 65 ms." */
export function sentence(r: Result): string {
  const { score, time } = r.entry;
  const unit = r.job.measure === "strict F1" ? " strict F1" : " right";
  const speed = time == null ? "" : `, ${fmtMs(time)}`;
  return `${r.job.short}: ${score.text}${unit} ${WHERE[r.at]} (${rankText(r)})${speed}.`;
}

/** Models with the nearest scores where this one does best, then its own family. */
export function similar(
  modelId: string,
  rows: Row[],
  deployments: Deployment[],
  most = 6,
): string[] {
  const best = resultsOf(modelId, rows)[0];
  const found = new Set<string>();
  if (best) {
    const board = boards(rows).find((b) => b.job.id === best.job.id && b.at === best.at);
    const mine = best.entry.score.value;
    const near = [...(board?.entries ?? [])].sort(
      (a, b) => Math.abs(a.score.value - mine) - Math.abs(b.score.value - mine),
    );
    for (const e of near) {
      if (e.row.deployment.model_id !== modelId) found.add(e.row.deployment.model_id);
      if (found.size >= most / 2) break;
    }
  }
  const family = deployments.find((d) => d.model_id === modelId)?.family;
  for (const d of deployments) {
    if (found.size >= most) break;
    if (d.family === family && d.model_id !== modelId) found.add(d.model_id);
  }
  return [...found];
}
