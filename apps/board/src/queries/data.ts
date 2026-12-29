import { use } from "react";
import type { Deployment, QuestionSet, Run, RunWithTrack, Spectrum } from "../types";

// Promise cache keyed by URL — survives re-renders; re-created on HMR, which is fine.
const cache = new Map<string, Promise<unknown>>();

function fetchJson<T>(path: string): Promise<T> {
  const cached = cache.get(path);
  if (cached) return cached as Promise<T>;
  const p = fetch(path).then((res) => {
    if (!res.ok) throw new Error(`${path}: HTTP ${res.status} — is build/*.json present?`);
    return res.json() as Promise<T>;
  });
  cache.set(path, p);
  return p;
}

export interface BoardData {
  deployments: Deployment[];
  /** decision, ner and typed-extract runs merged, each tagged with its track. */
  runs: RunWithTrack[];
  /** per-item difficulty over the canonical mixed-pool runs (spectrum.json). */
  spectrum: Spectrum;
}

async function loadBoardData(): Promise<BoardData> {
  const [deployments, decisionRuns, nerRuns, fieldRuns, spectrum] = await Promise.all([
    fetchJson<Deployment[]>("/data/deployments.json"),
    fetchJson<Run[]>("/data/decision.runs.json"),
    fetchJson<Run[]>("/data/ner.runs.json"),
    fetchJson<Run[]>("/data/typed-extract.runs.json"),
    fetchJson<Spectrum>("/data/spectrum.json"),
  ]);
  const runs: RunWithTrack[] = [
    ...decisionRuns.map((r) => ({ ...r, track: "decision" as const })),
    ...nerRuns.map((r) => ({ ...r, track: "ner" as const })),
    ...fieldRuns.map((r) => ({ ...r, track: "typed-extract" as const })),
  ];
  return { deployments, runs, spectrum };
}

let boardPromise: Promise<BoardData> | null = null;

export function boardData(): Promise<BoardData> {
  boardPromise ??= loadBoardData();
  return boardPromise;
}

/** Suspends until the lake JSON is loaded — wrap the route tree in <Suspense>. */
export function useBoardData(): BoardData {
  return use(boardData());
}

/** Every version 2 question with its answer. Only the questions page loads it. */
export function useQuestions(): QuestionSet[] {
  return use(fetchJson<QuestionSet[]>("/data/questions.json"));
}
