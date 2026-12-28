import type { Deployment, Run, RunWithTrack } from "../types";

// Benchmark v2: one row per deployment and place it ran. The same model on the
// GPU and on the laptop gives two rows, because their speeds never mix.

export const V2_SUITES = {
  main: "decision/mixed-v2",
  hard: "decision/hard-v2",
  pairs: "decision/contrast-v2",
  languages: "decision/languages-v2",
  spoken: "decision/speech-languages-v2",
  spans: "ner/spans-v2",
  records: "ner/records-v2",
  fields: "typed-extract/fields-v2",
  image: "decision/image-v2",
  imageHard: "decision/image-hard-v2",
  audio: "decision/audio-v2",
  video: "decision/video-v2",
} as const;

export interface V2Row {
  key: string;
  deployment: Deployment;
  main?: Run;
  hard?: Run;
  pairs?: Run;
  languages?: Run;
  spoken?: Run;
  spans?: Run;
  records?: Run;
  fields?: Run;
  image?: Run;
  imageHard?: Run;
  audio?: Run;
  video?: Run;
}

/** Models that take label names only, so they never see the descriptions.
 *  Fastino's cloud accepts descriptions for GLiNER2.5-multi alone. */
const NAMES_ONLY = /gliclass-(?!v4)|gliformer|gliner2|gliner-relex/i;
export const namesOnly = (d: Deployment) =>
  NAMES_ONLY.test(d.model_id) && d.deployment_id !== "gliner2.5-multi.fastino-chat";

const correct = (run?: Run) => run?.correct ?? 0;

/** Rows for one place: "hosted" or a machine id. Best total first. */
export function v2Rows(deployments: Deployment[], runs: RunWithTrack[], place: string): V2Row[] {
  const byId = new Map(deployments.map((d) => [d.deployment_id, d]));
  const rows = new Map<string, V2Row>();
  // a run that did not reach every question has no comparable score
  const size = new Map<string, number>();
  for (const r of runs) size.set(r.suite, Math.max(size.get(r.suite) ?? 0, r.items));
  const newer = (a: Run, b: Run) =>
    a.status === b.status ? a.started_at > b.started_at : a.status === "ok";
  for (const run of runs) {
    const slot = (Object.keys(V2_SUITES) as (keyof typeof V2_SUITES)[]).find(
      (k) => V2_SUITES[k] === run.suite,
    );
    const at = run.where.kind === "local" ? run.where.machine : "hosted";
    const deployment = byId.get(run.deployment);
    if (!slot || !deployment || at !== place || run.accuracy == null) continue;
    if (run.status === "failed" || run.status === "deferred") continue;
    if (run.items < (size.get(run.suite) ?? 0)) continue;
    const row = rows.get(run.deployment) ?? { key: `${place}/${run.deployment}`, deployment };
    const old = row[slot];
    if (!old || newer(run, old)) row[slot] = run;
    rows.set(run.deployment, row);
  }
  return [...rows.values()].sort(
    (a, b) =>
      correct(b.main) + correct(b.hard) - correct(a.main) - correct(a.hard) ||
      a.deployment.display.localeCompare(b.deployment.display),
  );
}
