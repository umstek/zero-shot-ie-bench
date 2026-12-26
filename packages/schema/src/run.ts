// Run schemas — append-only artifacts under runs/<track>/<yyyy-mm>/.
// Docs: docs/plan/04-data-model.md. Track-specific prediction payloads stay
// open (typed per track by the scorer); the fields below are the contract.
import { z } from "zod";

export const RunStatus = z.enum(["ok", "partial", "failed", "deferred"]);

export const RunWhere = z.discriminatedUnion("kind", [
  z.looseObject({
    kind: z.literal("hosted"),
    provider: z.string(),
    // the resolved deployment, so a run describes its own call without the
    // catalog at bench.git_sha (runs before 2026-12-04 carry neither)
    endpoint: z.string().optional(),
    adapter: z.string().optional(),
  }),
  z.looseObject({
    kind: z.literal("local"),
    machine: z.string(), // catalog/machines/<id>.yaml
    runtime: z.unknown(),
  }),
]);

export const RunMeta = z.looseObject({
  run_id: z.string().min(1),
  status: RunStatus,
  deferred_reason: z.string().nullable(),
  deployment: z.string(),
  model_version: z.string(),
  served_version: z.string().nullable(),
  where: RunWhere,
  suite: z.string(),
  suite_version: z.number(),
  suite_hash: z.string(),
  params: z.unknown(),
  params_hash: z.string().nullable(),
  bench: z.looseObject({
    version: z.string(),
    git_sha: z.string(),
  }),
  started_at: z.string(),
  finished_at: z.string().nullable(),
  totals: z.looseObject({
    items: z.number(),
    correct: z.number().nullable(),
    cost_usd: z.number(),
    p50_ms: z.number().nullable(),
    p95_ms: z.number().nullable(),
    errors: z.number(),
  }),
  source: z.string(), // bench | legacy-v0 | import:<name>
});

export const RunItem = z.looseObject({
  item_id: z.string().min(1),
  lang: z.string(),
  prediction: z.unknown(),
  gold: z.unknown(),
  correct: z.boolean().nullable(),
  score: z.number().nullable(),
  prob: z.number().nullable(),
  // full option → probability vector for a choice answer, when the adapter
  // reported one (prob alone feeds ECE; Brier needs the vector). Absent = none.
  probs: z.record(z.string(), z.number()).nullable().optional(),
  // Choice labels as requested at run time, independent of later suite versions.
  choice_options: z.array(z.string()).optional(),
  latency_ms: z.number().nullable(),
  compute_ms: z.number().nullable(), // measured inside the runner, not over HTTP
  cost_usd: z.number(),
  usage: z
    .looseObject({
      in: z.number().nullable(),
      out: z.number().nullable(),
    })
    .nullable(),
  error: z.string().nullable(),
  // Revision that answered this item, and the versioned hash of the request
  // identity. Absent = unknown, which never authorizes reuse.
  observed_revision: z.string().min(1).optional(),
  request_fingerprint: z
    .string()
    .regex(/^zsib-request-v\d+:[0-9a-f]{64}$/)
    .optional(),
});
export type RunMetaOut = z.output<typeof RunMeta>;
export type RunItemOut = z.output<typeof RunItem>;
