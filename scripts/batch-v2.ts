// Does asking several questions in one request change a hosted model's answer?
// Every main and harder v2 text is asked twice, back to back: its own question alone,
// then the same question among three others about the same text. Only the v2 question
// is scored. Spends money; answers go to --out, never to runs/. Rerun to resume.
import assert from "node:assert/strict";
import { appendFileSync, existsSync, mkdirSync, readFileSync } from "node:fs";
import { dirname } from "node:path";
import { parseArgs } from "node:util";
import { AdapterError, getAdapter } from "../bench/src/providers/index.ts";
import { describedQuestion } from "../bench/src/tracks/wording.ts";
import { loadCatalog } from "../packages/lake/src/index.ts";
import { acceptsChoice, deploymentStatus } from "../packages/schema/src/availability.ts";
import { checkDrafts } from "./plan-v2.ts";

const { values: args } = parseArgs({
  options: { out: { type: "string" }, "max-usd": { type: "string" }, only: { type: "string" } },
});
const cap = Number(args["max-usd"]);
assert(args.out && cap > 0, "Usage: --out <file.jsonl> --max-usd N [--only id,id]");
const out = args.out;
const key = process.env.OPENROUTER_API_KEY?.trim();
assert(key, "Missing OPENROUTER_API_KEY");

type Question = ReturnType<typeof describedQuestion>;
const choice = (instructions: string, criteria: Record<string, string>): Question => ({
  type: "choice",
  options: Object.keys(criteria),
  instructions,
  criteria,
});
const EXTRA = [
  describedQuestion(["positive", "negative", "neutral"]),
  describedQuestion(["technology", "business", "sports", "politics"]),
  choice("What language is this text written in?", {
    english: "The text is in English",
    spanish: "The text is in Spanish",
    french: "The text is in French",
  }),
  choice("Does the text state an amount of money?", {
    yes: "It states an amount of money",
    no: "It states no amount of money",
  }),
];
const same = (a: readonly string[], b: readonly string[]) =>
  [...a].sort().join() === [...b].sort().join();
/** Its own question at a rotating place among three others with different labels. */
export function batchOf(question: Question, index: number): { asked: Question[]; at: number } {
  const asked = EXTRA.filter((q) => !same(q.options, question.options)).slice(-3);
  const at = index % 4;
  asked.splice(at, 0, question);
  return { asked, at };
}

const rows = checkDrafts().rows.filter((r) => r.pool === "mixed" || r.pool === "hard");
const done = new Set<string>();
let spent = 0;
if (existsSync(out))
  for (const r of readFileSync(out, "utf8")
    .split("\n")
    .filter(Boolean)
    .map((l) => JSON.parse(l))) {
    spent += r.cost_usd;
    if (r.error === null || r.error === "model refused")
      done.add(`${r.deployment}/${r.item_id}/${r.n}`);
  }
mkdirSync(dirname(out), { recursive: true });

const only = args.only?.split(",");
const jobs = loadCatalog().models.flatMap((m) =>
  m.deployments.flatMap((d) =>
    d.kind === "hosted" &&
    d.provider === "openrouter" &&
    d.adapter === "openrouter.systemone" &&
    acceptsChoice(m.claims) &&
    deploymentStatus({ ...d, status: d.status ?? m.status }) === "active" &&
    (!only || only.includes(d.id))
      ? [d]
      : [],
  ),
);
async function work(d: (typeof jobs)[number]) {
  const adapter = getAdapter(d.adapter);
  let failures = 0;
  for (const [i, row] of rows.entries()) {
    const question = describedQuestion(row.options, row.pool === "hard");
    const batch = batchOf(question, i);
    for (const { asked, at } of [{ asked: [question], at: 0 }, batch]) {
      if (done.has(`${d.id}/${row.id}/${asked.length}`)) continue;
      if (spent >= cap || failures >= 3) return;
      const items = asked.map((q, k) => ({
        item_id: `q${k}`,
        input: { text: row.input, images: [] },
        question: q,
      }));
      for (let attempt = 0; ; attempt++) {
        // another model may have reached the cap while this one waited
        if (spent >= cap) return;
        const start = performance.now();
        let wait = 0;
        let answer: { prediction: unknown; error: string | null } = {
          prediction: null,
          error: null,
        };
        let cost = 0;
        let unpriced = false;
        try {
          const response = await adapter.send(
            { model_id: d.endpoint, items },
            {
              baseUrl: "https://openrouter.ai/api/v1",
              auth: { OPENROUTER_API_KEY: key as string },
              params: d.params,
              endpoint: d.endpoint,
              fetchImpl: ((u, o) =>
                fetch(u, { ...o, signal: AbortSignal.timeout(60_000) })) as typeof fetch,
            },
          );
          const reported = (response.usage as { cost?: number } | null)?.cost;
          unpriced = typeof reported !== "number";
          cost = reported ?? 0;
          const r = response.results[at];
          answer = { prediction: r?.prediction ?? null, error: r ? r.error : "missing result" };
        } catch (err) {
          const e = err as AdapterError;
          if (err instanceof AdapterError && [425, 429, 503].includes(e.status ?? 0) && attempt < 3)
            wait = e.retryAfterMs ?? 3000 * 2 ** attempt;
          if (wait > 60_000) return;
          answer.error = String(e.message).slice(0, 300);
        }
        if (wait) {
          await Bun.sleep(wait);
          continue;
        }
        spent += cost;
        failures = answer.error && answer.error !== "model refused" ? failures + 1 : 0;
        const record = {
          deployment: d.id,
          item_id: row.id,
          n: asked.length,
          at,
          ...answer,
          correct: answer.prediction === row.gold,
          cost_usd: cost,
          latency_ms: Math.round(performance.now() - start),
        };
        appendFileSync(out, `${JSON.stringify(record)}\n`);
        // the cap cannot hold a route that does not say what it charged
        if (unpriced) return;
        break;
      }
    }
  }
}
await Promise.all(
  Array.from({ length: 14 }, async () => {
    for (let d = jobs.shift(); d; d = jobs.shift()) await work(d);
  }),
);
console.log(`spent $${spent.toFixed(4)}`);
