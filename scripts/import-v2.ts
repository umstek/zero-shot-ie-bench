// Turn answers collected outside the bench CLI into append-only run records.
// Hosted: the JSONL that gap-v2.ts writes. Local: a directory of worker outputs.
// Every answer is checked against the signed suite before anything is written,
// and an existing run is never touched. Makes no model calls.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";
import { parseArgs } from "node:util";
import { RunWriter } from "../bench/src/run/writer.ts";
import { askedQuestion } from "../bench/src/tracks/wording.ts";
import { percentile } from "../packages/lake/src/aggregate.ts";
import { loadCatalog, loadNerSuite } from "../packages/lake/src/load.ts";
import { parseSpans, scoreNer } from "../packages/lake/src/ner.ts";
import { loadSuite } from "../packages/lake/src/suite.ts";
import type { RunItemOut, RunMetaOut } from "../packages/schema/src/run.ts";
import type { SuiteItemOut } from "../packages/schema/src/suite.ts";

export type Answer = {
  item_id: string;
  prediction: unknown;
  prob: number | null;
  probs?: Record<string, number> | null;
  error: string | null;
  latency_ms?: number | null;
  compute_ms?: number | null;
  cost_usd?: number;
  cost_reported?: boolean;
};

const sha = (value: unknown) => createHash("sha256").update(JSON.stringify(value)).digest("hex");

/** What a worker was sent for a suite item, under the ID that marks its wording. */
export function workerRequest(suite: string, item: SuiteItemOut) {
  const mark =
    { "decision/mixed-v2": "#d", "decision/contrast-v2": "#d", "decision/hard-v2": "#f" }[suite] ??
    "";
  const { type, options, instructions, criteria } = askedQuestion(suite, item.question);
  const id = item.item_id + mark;
  const question = { type, options, ...(instructions ? { instructions, criteria } : {}) };
  // a media file is named by its digest; the worker adds the bytes after hashing
  const { text, media } = item.input;
  const body = { id, input: { text, images: [], ...(media ? { media } : {}) }, question };
  return { id, hash: sha(body), body };
}

/** Score one answer. An error, a refusal, no label or an unknown one is wrong, not skipped. */
export function scoreItem(item: SuiteItemOut, a: Answer): RunItemOut {
  const options = item.question.options ?? [];
  const ner = item.question.type === "ner-labels";
  let correct = false;
  if (a.error === null && ner) {
    const text = item.input.text ?? "";
    const gold = parseSpans(item.gold, text, new Set(options));
    assert(gold, item.item_id);
    const spans = parseSpans(a.prediction, text, new Set(options));
    correct = spans !== null && scoreNer(spans, gold).correct;
  } else if (a.error === null) correct = a.prediction === item.gold;
  return {
    item_id: item.item_id,
    lang: item.lang,
    prediction: a.prediction,
    gold: item.gold,
    correct,
    score: null,
    prob: a.prob,
    ...(a.probs ? { probs: a.probs } : {}),
    ...(ner ? {} : { choice_options: options }),
    latency_ms: a.latency_ms ?? null,
    compute_ms: a.compute_ms ?? null,
    cost_usd: a.cost_usd ?? 0,
    ...(a.cost_reported === false ? { cost_reported: false } : {}),
    usage: null,
    error: a.error,
  };
}

export function totals(items: RunItemOut[], local: boolean): RunMetaOut["totals"] {
  const ms = items
    .map((i) => (local ? i.compute_ms : i.latency_ms))
    .filter((v): v is number => typeof v === "number")
    .sort((a, b) => a - b);
  return {
    items: items.length,
    correct: items.filter((i) => i.correct).length,
    cost_usd: items.reduce((sum, i) => sum + i.cost_usd, 0),
    p50_ms: percentile(ms, 50),
    p95_ms: percentile(ms, 95),
    errors: items.filter((i) => i.error !== null).length,
  };
}

type Cohort = {
  deployment: string;
  model_version: string;
  where: RunMetaOut["where"];
  served_version: string | null;
  params?: Record<string, unknown>;
  started_at: string;
  finished_at: string;
  answers: Map<string, Answer>;
};

const readRows = (path: string) =>
  readFileSync(path, "utf8")
    .split("\n")
    .filter(Boolean)
    .map((line) => JSON.parse(line));

function hosted(path: string, suite: string): Cohort[] {
  const deployments = new Map(
    loadCatalog().models.flatMap((m) => m.deployments.map((d) => [d.id, d] as const)),
  );
  const pool = {
    "decision/mixed-v2": "mixed",
    "decision/contrast-v2": "contrast",
    "decision/hard-v2": "hard",
  }[suite];
  assert(pool, `no hosted answers for ${suite}`);
  const codes = new Map(
    loadSuite(suite).items.map((i) => [
      i.item_id,
      sha([i.lang, i.item_id, i.input.text, i.question.options]).slice(0, 16),
    ]),
  );
  const groups = new Map<string, ReturnType<typeof readRows>>();
  for (const row of readRows(path)) {
    assert(row.described !== false, `${path}: bare wording`);
    if (row.pool === pool) groups.set(row.deployment, [...(groups.get(row.deployment) ?? []), row]);
  }
  return [...groups].map(([id, rows]) => {
    const d = deployments.get(id);
    assert(d?.kind === "hosted", `unknown hosted deployment ${id}`);
    const setup = (r: (typeof rows)[number]) => JSON.stringify([r.model_version, r.params]);
    assert(
      rows.every((r) => setup(r) === setup(rows[0])),
      `${id}: answers from different versions or settings`,
    );
    const answers = new Map<string, Answer>();
    for (const row of rows) {
      const code = codes.get(row.item_id);
      assert(!code || row.code === code, `${id}: ${row.item_id} was asked a different question`);
      const old = answers.get(row.item_id);
      // Keep the answer when an earlier or later attempt failed, but every charge.
      const best = old && !old.error ? old : row;
      answers.set(row.item_id, { ...best, cost_usd: (old?.cost_usd ?? 0) + row.cost_usd });
    }
    const at = rows.map((r) => r.at as string).sort();
    return {
      deployment: id,
      model_version: rows[0].model_version,
      where: { kind: "hosted", provider: d.provider, endpoint: d.endpoint, adapter: d.adapter },
      params: rows[0].params ?? {},
      served_version: rows.findLast((r) => r.served_version)?.served_version ?? null,
      started_at: at[0] ?? "",
      finished_at: at.at(-1) ?? "",
      answers,
    };
  });
}

function local(dir: string, suffix: string, suite: string, machine: string): Cohort[] {
  const { models, machines } = loadCatalog();
  const spec = machines.find((m) => m.id === machine);
  assert(spec, `unknown machine ${machine}`);
  const all = models.flatMap((m) =>
    m.deployments.flatMap((d) => (d.kind === "local" ? [{ model: m.id, d }] : [])),
  );
  const asked = loadSuite(suite).items.map((i) => ({ ...workerRequest(suite, i), item: i }));
  const files = readdirSync(dir).filter((f) => f.endsWith(`${suffix}.jsonl`));
  return files.flatMap((file) => {
    const rows = new Map(readRows(join(dir, file)).map((r) => [r.item_id, r]));
    if (!asked.some((a) => rows.has(a.id))) return []; // a model for the other track
    const [first] = rows.values();
    const setup = (r: typeof first) =>
      JSON.stringify([r.model, r.revisions, r.torch, r.transformers, r.threads, r.gpu]);
    assert(
      [...rows.values()].every((r) => setup(r) === setup(first)),
      `${file}: answers from different models or machines`,
    );
    // a GPU machine's answers must come from its GPU, a laptop's from its processor
    assert.equal(first.gpu ?? null, spec.gpus[0]?.model ?? null, `${file}: not run on ${machine}`);
    const name = first.model as string;
    const short = name.split("/").at(-1);
    const own = all.filter((x) => x.d.id === name);
    const hits = own.length
      ? own
      : all.filter((x) =>
          [x.model, x.model.split("/").at(-1), x.d.id.replace(/\.local$/, "")].includes(name),
        );
    const hit = hits.length > 1 ? hits.find((x) => x.d.id === `${short}.local`) : hits[0];
    assert(hit, `${file}: no local deployment for ${name}`);
    const answers = new Map<string, Answer>();
    for (const { id, hash, item } of asked) {
      const row = rows.get(id);
      if (!row) continue;
      assert.equal(row.request, hash, `${file}: ${id} was asked a different question`);
      answers.set(item.item_id, { ...row, item_id: item.item_id });
    }
    const at = statSync(join(dir, file)).mtime.toISOString();
    const { torch, transformers, threads, gpu, revisions } = first;
    const device = gpu ? "cuda" : "cpu";
    return {
      deployment: hit.d.id,
      model_version: hit.d.version,
      where: {
        kind: "local" as const,
        machine,
        runtime: { ...hit.d.runtime, device, torch, transformers, threads, gpu, revisions },
      },
      served_version: null,
      // The worker logs no per-answer clock; both are when its file was finished.
      started_at: at,
      finished_at: at,
      answers,
    };
  });
}

if (import.meta.main) {
  const { values: args } = parseArgs({
    options: {
      suite: { type: "string" },
      hosted: { type: "string" },
      local: { type: "string" },
      suffix: { type: "string", default: "" },
      machine: { type: "string" },
      write: { type: "boolean", default: false },
    },
  });
  assert(
    args.suite && !!args.hosted !== !!(args.local && args.machine),
    "Usage: --suite <id> (--hosted <file.jsonl> | --local <dir> --machine <id> [--suffix s]) [--write]",
  );
  const suite = loadSuite(args.suite);
  if (suite.meta.track === "ner") loadNerSuite(args.suite);
  const cohorts = args.hosted
    ? hosted(args.hosted, args.suite)
    : local(args.local ?? "", args.suffix, args.suite, args.machine ?? "");
  let written = 0;
  for (const c of cohorts.sort((a, b) => a.deployment.localeCompare(b.deployment))) {
    const items = suite.items.flatMap((item) => {
      const answer = c.answers.get(item.item_id);
      return answer ? [scoreItem(item, answer)] : [];
    });
    const sum = totals(items, c.where.kind === "local");
    // A refusal is an answer; anything else that failed leaves the run partial.
    const gaps = items.filter((i) => i.error && i.error !== "model refused").length;
    const complete = items.length === suite.items.length && gaps === 0;
    const place = c.where.kind === "local" ? c.where.machine : "hosted";
    let runId = [args.suite.split("/")[1], place, c.deployment, c.finished_at.slice(0, 10)]
      .join("-")
      .replaceAll(/[^\w.-]/g, "_");
    const month = c.started_at.slice(0, 7);
    const file = (id: string) => `runs/${suite.meta.track}/${month}/${id}.meta.json`;
    const root = join(import.meta.dir, "..");
    // a second set of answers from the same day gets its own ID
    if (
      existsSync(join(root, file(runId))) &&
      JSON.parse(readFileSync(join(root, file(runId)), "utf8")).finished_at !== c.finished_at
    )
      runId += `T${c.finished_at.slice(11, 19).replaceAll(":", "")}`;
    const path = file(runId);
    console.log(
      `${sum.correct}/${suite.items.length}${complete ? "" : ` partial (${gaps} failed, ${suite.items.length - items.length} missing)`} ${path}`,
    );
    if (!args.write || existsSync(join(root, path))) continue;
    const identity = {
      deployment: c.deployment,
      model_version: c.model_version,
      suite: suite.id,
      suite_version: suite.meta.version,
      suite_hash: suite.hash,
      params: c.params ?? {},
    };
    const writer = new RunWriter(identity, c.where, runId);
    for (const item of items) writer.push(item);
    await writer.write({
      status: complete ? "ok" : "partial",
      served_version: c.served_version,
      totals: sum,
      source: "import:v2",
      started_at: c.started_at,
      finished_at: c.finished_at,
    });
    written++;
  }
  console.log(`${cohorts.length} deployments, ${written} runs written`);
}
