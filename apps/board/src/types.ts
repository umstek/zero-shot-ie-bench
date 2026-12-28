// Shapes of the lake build output (build/*.json), as produced by packages/lake.
// Plain structural types — the lake already validated the source data.

export type Track = "decision" | "ner" | "typed-extract";
export type DeploymentKind = "hosted" | "local";

export interface PerLanguageStat {
  lang: string;
  items: number | null;
  correct: number | null;
  accuracy: number | null;
}

export interface RunWhere {
  kind: DeploymentKind;
  provider?: string;
  endpoint?: string;
  machine?: string;
}

/** A ratio with a zero denominator is null (unscored). */
export interface NerCorpusPrf {
  tp: number;
  fp: number;
  fn: number;
  precision: number | null;
  recall: number | null;
  f1: number | null;
}

/** Span metrics of a NER run. `summary`: recorded totals only; `invalid`: some
 *  answers are not typed spans; `unavailable`: not comparable with the suite. */
export type NerMetrics =
  | {
      status: "scored";
      documents: number;
      strict: NerCorpusPrf;
      overlap: NerCorpusPrf;
      per_label: Record<string, { tp: number; fp: number; fn: number }>;
    }
  | { status: "summary" }
  | { status: "invalid"; documents: number; invalid_documents: number }
  | { status: "unavailable"; reason: string };

export interface Run {
  run_id: string;
  deployment: string;
  model_version: string;
  suite: string;
  suite_version: number;
  status: string;
  source?: string;
  started_at: string;
  where: RunWhere;
  items: number;
  correct: number | null;
  accuracy: number | null;
  cost_usd: number;
  errors: number;
  p50_ms: number | null;
  p95_ms: number | null;
  /** calibration over the items that stored probabilities — null when the
   *  run stored none (every run from before the capture) */
  brier: number | null;
  ece: number | null;
  /** NER suites only; `accuracy` there is document exact match */
  ner?: NerMetrics;
  /** contrast-v2 only: pairs with both members right */
  pairs?: { correct: number; total: number };
  /** language suites only: naming the language, and reading it */
  languages?: Record<"which" | "read", { correct: number; total: number }>;
  /** typed-extract only: field counts; `accuracy` needs a whole document right */
  fields?: Record<"present" | "absent", { correct: number; total: number }> & {
    correct: number;
    total: number;
  };
  per_language: PerLanguageStat[] | null;
  /** legacy-v0 bookkeeping: per-question cost figure (list-price derived when
   *  the provider reported tokens but no $); present on all lake rows */
  v0_per_question?: number | null;
  v0_tiers?: Record<string, number> | null;
  v0_cells?: Record<string, string> | null;
}

/** A run tagged with the track it belongs to (decision + ner lakes merged). */
export interface RunWithTrack extends Run {
  track: Track;
}

export interface SpectrumItem {
  item_id: string;
  lang: string;
  attempts: number;
  correct: number;
  accuracy: number | null;
}

/** build/spectrum.json — per-item difficulty over the canonical mixed-pool runs. */
export interface Spectrum {
  suite: string;
  systems: number;
  items: SpectrumItem[];
}

export interface DeploymentLatestRun {
  run_id: string;
  suite: string;
  started_at: string;
  accuracy: number | null;
  cost_usd: number;
  /** of that latest run; null when it stored no probabilities */
  brier?: number | null;
  ece?: number | null;
}

export interface DeploymentClaims {
  tracks: string[];
  modalities: string[];
  languages: string | string[] | null;
}

export interface DeploymentRequires {
  /** null = not estimated in the catalog yet */
  vram_gb: number | null;
  ram_gb: number | null;
  accel: string;
  note?: string;
}

export interface Deployment {
  deployment_id: string;
  model_id: string;
  display: string;
  /** Absent on a few catalog entries — treat as "unknown". */
  zdr_safe?: boolean | null;
  expires_on?: string;
  provider_docs?: string;
  tryable?: boolean;
  family: string;
  org: string;
  license: string;
  open_weights: boolean;
  status: string;
  claims: DeploymentClaims;
  kind: DeploymentKind;
  version: string;
  /** hosted only */
  provider?: string;
  /** local only */
  runner?: string;
  requires?: DeploymentRequires;
  feasible_on?: Record<string, boolean>;
  latest_run?: DeploymentLatestRun;
}

/** One version 2 question (build/questions.json). */
export interface Question {
  id: string;
  /** null when the question asks which language it is */
  lang: string | null;
  type: "choice" | "ner-labels" | "typed-extract";
  text: string | null;
  media?: { type: "image" | "audio" | "video"; url: string } | null;
  ask: string | null;
  options: string[] | null;
  criteria: Record<string, string> | null;
  fields: Record<string, { type: string; instructions: string }> | null;
  gold: unknown;
}

export interface QuestionSet {
  id: string;
  title: string;
  input: "text" | "image" | "audio" | "video";
  /** who checked the answers, where the set says so */
  reviewers: string | null;
  items: Question[];
  /** one character per question: the option picked ("-" for none), or 1 and 0 for
   *  right and wrong where the answer is not a choice */
  systems: { deployment: string; answers: string }[];
}
