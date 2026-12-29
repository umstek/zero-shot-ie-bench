// Ask hosted deployments only the v2 questions they have no stored answer for.
// Dry run by default. --send spends money and stops starting requests at --max-usd;
// --max-usd is a stop line, not a guarantee: a request that costs more than the
// amount held for it, or one already in flight, can end over it. Never writes to runs/.
import assert from "node:assert/strict";
import { appendFileSync, existsSync, mkdirSync, readFileSync } from "node:fs";
import { dirname } from "node:path";
import { parseArgs } from "node:util";
import { AdapterError, getAdapter } from "../bench/src/providers/index.ts";
import { describedQuestion } from "../bench/src/tracks/wording.ts";
import { loadCatalog } from "../packages/lake/src/index.ts";
import { loadRuns } from "../packages/lake/src/load.ts";
import { acceptsChoice, deploymentStatus } from "../packages/schema/src/availability.ts";
import { checkDrafts, inventory, review } from "./plan-v2.ts";

const { values: args } = parseArgs({
  options: {
    provider: { type: "string" },
    pools: { type: "string", default: "mixed" },
    out: { type: "string" },
    "max-usd": { type: "string" },
    described: { type: "boolean", default: false },
    send: { type: "boolean", default: false },
  },
});
assert(
  args.provider && args.out,
  "Usage: --provider <id> --out <file.jsonl> [--pools a,b] [--described] [--send --max-usd N]",
);
const out = args.out;
const cap = Number(args["max-usd"] ?? 0);
assert(!args.send || (Number.isFinite(cap) && cap > 0), "--send needs --max-usd above 0");

const pools = args.pools.split(",");
const { rows, mixed } = checkDrafts();
const codes = new Map(review(rows, true).map((r) => [r.id, r.code]));
const wanted = rows.filter((r) => pools.includes(r.pool));
assert(wanted.length && wanted.every((r) => typeof r.gold === "string"), "choice pools only");

// Without its rules the hard pool is a different, unfair question.
assert(args.described || !pools.some((p) => p.startsWith("hard")), "hard pools need --described");

const catalog = loadCatalog();
const provider = catalog.providers.find((p) => p.id === args.provider);
assert(provider, `unknown provider ${args.provider}`);
const runs = loadRuns();
const reused = new Map(inventory(mixed, runs).map((r) => [r.deployment, new Set(r.candidates)]));
const perItem = new Map<string, number>();
for (const { meta } of runs) {
  if (meta.totals.items > 0)
    perItem.set(
      meta.deployment,
      Math.max(perItem.get(meta.deployment) ?? 0, meta.totals.cost_usd / meta.totals.items),
    );
}

const paramsOf = new Map(
  catalog.models.flatMap((m) =>
    m.deployments.flatMap((d) => (d.kind === "hosted" ? [[d.id, d.params] as const] : [])),
  ),
);

// Question IDs are numbered in order and could hint at the answer, so they are never sent.
const ASKED = "question";

// A refusal is the model's answer: scored wrong and never retried.
const REFUSED = "model refused";
// Resume: only answers and refusals count as done, but every charge counts as spent.
// An answer to an older version or other settings is an answer to a different request.
const done = new Set<string>();
const requestKey = (id: string, code: unknown, version: string, params: unknown) =>
  JSON.stringify([id, code, version, params ?? null]);
let spent = 0;
if (existsSync(out)) {
  for (const line of readFileSync(out, "utf8").split("\n").filter(Boolean)) {
    const r = JSON.parse(line);
    // One file holds one wording: resuming across wordings would skip unasked questions.
    assert(
      r.described === undefined || r.described === args.described,
      `${out} holds answers to the ${r.described ? "described" : "bare"} wording`,
    );
    spent += r.cap_usd;
    if (r.error !== null && r.error !== REFUSED) continue;
    // Rows written before params were stored count as asked with today's settings.
    const params = "params" in r ? r.params : paramsOf.get(r.deployment);
    done.add(requestKey(r.deployment, r.code, r.model_version, params));
  }
}

const jobs = catalog.models.flatMap((model) =>
  model.deployments.flatMap((d) => {
    if (d.kind !== "hosted" || d.provider !== provider.id || !acceptsChoice(model.claims))
      return [];
    if (deploymentStatus({ ...d, status: d.status ?? model.status }) !== "active") return [];
    const items = wanted.filter(
      (r) =>
        !(
          r.pool === "mixed" &&
          !args.described &&
          // stored answers came from a different question wording
          !d.params?.choice_as_noul &&
          reused.get(d.id)?.has(`${r.lang}/${r.id}`)
        ) && !done.has(requestKey(d.id, codes.get(r.id), d.version, d.params)),
    );
    const known = perItem.get(d.id);
    // Hold back well above the past average until the real charge is known.
    return [{ model, d, items, known, hold: Math.max((known ?? 0) * 5, 0.0005) }];
  }),
);
const todo = jobs.filter((j) => j.items.length);
const count = todo.reduce((n, j) => n + j.items.length, 0);
const estimate = todo.reduce((s, j) => s + j.items.length * (j.known ?? 0), 0);
console.log(
  `${todo.length} of ${jobs.length} active deployments, ${count} requests, estimate $${estimate.toFixed(3)}, already spent $${spent.toFixed(4)}`,
);
console.log(
  "no past price:",
  todo.filter((j) => j.known === undefined).map((j) => j.d.id),
);
if (!args.send) {
  for (const j of todo) console.log(`${j.d.id}: ${j.items.map((r) => r.id).join(" ")}`);
  process.exit(0);
}

const auth: Record<string, string> = {};
for (const name of provider.auth ?? []) {
  const value = process.env[name]?.trim();
  assert(value, `Missing ${name}`);
  auth[name] = value;
}

// Fail on an unwritable file now, not after paying for the first answer.
mkdirSync(dirname(out), { recursive: true });
appendFileSync(out, "");

let held = 0;
let stopped = false;
const MAX_WAIT_MS = 120_000;
async function work({ model, d, items, known, hold }: (typeof todo)[number]) {
  const adapter = getAdapter(d.adapter);
  const ctx = {
    baseUrl: provider?.base_url ?? "",
    auth,
    params: d.params,
    endpoint: d.endpoint,
    model: d.endpoint.startsWith("http")
      ? (model.versions.find((v) => v.id === d.version)?.api_slug ?? undefined)
      : undefined,
  };
  let failures = 0;
  for (const row of items) {
    // One ID for all retries of an item: Djev bills a new ID as a new request.
    const operationId = provider?.id === "djev" ? crypto.randomUUID() : undefined;
    for (let attempt = 0; ; attempt++) {
      if (stopped || spent + held + hold > cap) {
        stopped = true;
        return;
      }
      held += hold;
      const start = performance.now();
      let retry: number | null = null;
      try {
        const question = args.described
          ? describedQuestion(row.options, row.pool.startsWith("hard"))
          : { type: "choice" as const, options: row.options };
        const input = { text: row.input, images: [] };
        const response = await adapter.send(
          { model_id: d.endpoint, items: [{ item_id: ASKED, input, question }] },
          {
            ...ctx,
            operationId,
            fetchImpl: ((u, i) =>
              fetch(u, { ...i, signal: AbortSignal.timeout(60_000) })) as typeof fetch,
          },
        );
        const result = response.results.find((r) => r.item_id === ASKED);
        const usage = (response.usage ?? {}) as Record<string, unknown>;
        const reported = usage.cost ?? usage.cost_usd;
        const cost = typeof reported === "number" ? reported : 0;
        const prediction = result?.prediction ?? null;
        const error = !result
          ? "missing result"
          : (result.error ?? (row.options.includes(String(prediction)) ? null : "not an option"));
        save(
          prediction,
          result?.prob ?? null,
          result?.probs ?? null,
          cost,
          typeof reported === "number",
          error,
          typeof response.served_version === "string" ? response.served_version : null,
          Math.round(performance.now() - start),
        );
        failures = error && error !== REFUSED ? failures + 1 : 0;
      } catch (err) {
        const status = err instanceof AdapterError ? err.status : null;
        const message = err instanceof Error ? err.message : String(err);
        if (err instanceof AdapterError && [425, 429, 503].includes(status ?? 0) && attempt < 3)
          retry = err.retryAfterMs ?? Math.min(3000 * 2 ** attempt, 30_000);
        // Never ask sooner than the provider allows; a long wait is left for a resume.
        if (retry !== null && retry > MAX_WAIT_MS) {
          console.log(`${d.id}: asked to wait ${Math.round(retry / 1000)} s, left for later`);
          return;
        }
        if (retry === null) {
          save(null, null, null, 0, false, message.slice(0, 300), null, null);
          failures++;
          if (status === 401 || status === 402) stopped = true;
        }
      } finally {
        held -= hold;
      }
      if (retry === null) break;
      await Bun.sleep(retry);
    }
    if (failures >= 3) {
      console.log(`${d.id}: stopped after 3 failures in a row`);
      return;
    }

    function save(
      prediction: unknown,
      prob: number | null,
      probs: unknown,
      cost_usd: number,
      cost_reported: boolean,
      error: string | null,
      served_version: string | null,
      latency_ms: number | null,
    ) {
      // An unreported charge counts at the held amount, except on routes sold as free.
      const cap_usd = cost_reported || d.endpoint.endsWith(":free") ? cost_usd : hold;
      spent += cap_usd;
      const record = {
        deployment: d.id,
        described: args.described,
        model_version: d.version,
        params: d.params ?? null,
        code: codes.get(row.id),
        item_id: row.id,
        pool: row.pool,
        prediction,
        prob,
        // the full label distribution; the scalar alone cannot give a Brier score
        ...(probs ? { probs } : {}),
        cost_usd,
        cost_reported,
        cap_usd,
        served_version,
        latency_ms,
        error,
      };
      appendFileSync(out, `${JSON.stringify({ ...record, at: new Date().toISOString() })}\n`);
    }
  }
}
const queue = [...todo];
await Promise.all(
  Array.from({ length: 6 }, async () => {
    for (let job = queue.shift(); job && !stopped; job = queue.shift()) await work(job);
  }),
);
console.log(`spent $${spent.toFixed(4)}${stopped ? " (stopped early)" : ""}`);
