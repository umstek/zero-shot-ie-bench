// The TypeSafe "System One" wire shared by the hosted decision adapters
// (typesafe.systemone, fastino.systemone, workers-ai.clef) —
// engines/jev_client.py is the contract: POST {model, state, questions}
// with Bearer auth; answer rows come back keyed by question name as
//   {choice: {pick, probabilities}} | {noul: number} | {score: number}
// OpenRouter's /systemone route answers a choice with the picked label as a
// sibling string and the distribution keyed by label:
//   {choice: "label", probabilities: {label: p, …}, confidence: p}
// Cloudflare's /ai/run wraps the payload in the REST v4 envelope
// ({success, result: {model, answers, usage}}), so the unwrap tolerates
// both flat and wrapped responses (jev_client.ask unwraps `result` when
// `answers` is not top-level).
import type { TrackRequestOut, TrackResponseOut } from "@zsib/schema";
import { type AdapterContext, AdapterError } from "./types.ts";
import { bodyModel, inputText, mergeUsage, postJson, safeJson } from "./wire.ts";

type TrackItem = TrackRequestOut["items"][number];

type ResultRow = TrackResponseOut["results"][number];

type MappedAnswer = Pick<ResultRow, "prediction" | "prob" | "error"> & {
  /** option → probability, set only when the wire labels the distribution */
  probs?: Record<string, number>;
};

/** The bench's track-typed question → the System One question row.
 *  jev_client.choice() is the contract: {type: "choice", instructions,
 *  criteria: {option: description|null}} — bare suite options carry null
 *  descriptions. Anything else forwards untouched so noul/score questions
 *  keep their native shape. */
export function systemoneQuestion(item: TrackItem): unknown {
  const q = item.question as
    | { type?: string; options?: string[]; instructions?: string }
    | undefined;
  if (q?.type === "choice" && q.options) {
    const criteria: Record<string, string | null> = {};
    for (const option of q.options) criteria[option] = null;
    return {
      type: "choice",
      instructions: q.instructions ?? "Choose the best option.",
      criteria,
    };
  }
  return item.question;
}

type AnswerRow = {
  choice?: string | { pick?: string; probabilities?: number[] };
  /** option probabilities: the TypeSafe wire's option-aligned list, or — on
   *  OpenRouter's decisions route — keyed by option label */
  probabilities?: number[] | Record<string, number>;
  /** OpenRouter's own confidence in the picked option */
  confidence?: number;
  noul?: unknown;
  score?: unknown;
};

function finite(n: unknown): number | null {
  return typeof n === "number" && Number.isFinite(n) ? n : null;
}

/** the distribution when the wire keys it by option label (every value a
 *  finite number); null for a list, a scalar, or anything malformed */
function labelledProbs(value: unknown): Record<string, number> | null {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return null;
  const out: Record<string, number> = {};
  for (const [label, p] of Object.entries(value)) {
    const n = finite(p);
    if (n === null) return null;
    out[label] = n;
  }
  return out;
}

/** RunItem.prob is the picked option's own probability and RunItem.probs the
 *  labelled distribution. OpenRouter answers a choice with
 *  {choice: "label", probabilities: {label: p, …}, confidence: p}: the label
 *  is looked up, never assumed to be the maximum, and `confidence` stands in
 *  when the picked label is missing from the distribution or there is none.
 *  An unlabelled list (the TypeSafe wire) only tells the maximum. */
function choiceProbabilities(
  pick: string | null,
  row: Pick<AnswerRow, "probabilities" | "confidence">,
): { prob: number | null; probs?: Record<string, number> } {
  const labelled = labelledProbs(row.probabilities);
  if (labelled) {
    if (pick === null) return { prob: null, probs: labelled };
    const own = finite(labelled[pick]) ?? finite(row.confidence);
    return { prob: own, probs: labelled };
  }
  const list = row.probabilities;
  if (Array.isArray(list) && list.length > 0) return { prob: finite(Math.max(...list)) };
  return { prob: finite(row.confidence) };
}

function mapAnswerRow(answer: unknown): MappedAnswer {
  const row = answer as AnswerRow | undefined;
  if (typeof row?.choice === "string") {
    // the v0 readers (jev_client/bench) read answers[name].choice directly
    // as the picked option string
    const { prob, probs } = choiceProbabilities(row.choice, row);
    return { prediction: row.choice, prob, ...(probs ? { probs } : {}), error: null };
  }
  if (row && typeof row.choice === "object" && row.choice !== null) {
    const pick = typeof row.choice.pick === "string" ? row.choice.pick : null;
    const { prob, probs } = choiceProbabilities(pick, {
      probabilities: row.choice.probabilities ?? row.probabilities,
      confidence: row.confidence,
    });
    return {
      prediction: pick,
      prob,
      ...(probs ? { probs } : {}),
      error: pick === null ? "choice answer without pick" : null,
    };
  }
  if (typeof row?.noul === "number") {
    // noul answers ARE a probability (openrouter_client.noul_classify
    // reads answers[name].noul as the yes-probability)
    return { prediction: row.noul, prob: row.noul, error: null };
  }
  if (typeof row?.score === "number") {
    return { prediction: row.score, prob: null, error: null };
  }
  return {
    prediction: null,
    prob: null,
    error: answer === undefined ? "no answer for item" : "unrecognized answer row",
  };
}

/** Cloudflare's REST v4 failure envelope can ride HTTP 200
 *  ({"success": false, "errors": [...]}); a flat payload has no `success`
 *  field and passes through. */
function unwrapSystemone(payload: unknown, provider: string): Record<string, unknown> {
  if (typeof payload !== "object" || payload === null) {
    throw new AdapterError(
      `${provider} response is not an object: ${safeJson(payload)}`,
      null,
      null,
    );
  }
  const p = payload as Record<string, unknown>;
  if (p.success === false) {
    throw new AdapterError(
      `${provider} envelope failure: ${safeJson(p.errors ?? p.messages ?? p)}`,
      null,
      null,
    );
  }
  if (!("answers" in p) && p.result && typeof p.result === "object") {
    return p.result as Record<string, unknown>;
  }
  return p;
}

/** Send one track request over the System One wire. The request carries a
 *  single `state`, so items are grouped by input text — the bench runs one
 *  item per request through these adapters, and shared-text batches stay a
 *  single call (jev_client.classify's batching embeds the text in the
 *  question instructions; the bench keeps the text in the state). */
export async function sendSystemone(
  req: TrackRequestOut,
  ctx: AdapterContext,
  opts: { url: string; bearer: string | undefined; provider: string },
): Promise<TrackResponseOut> {
  if (req.items.length === 0) throw new AdapterError("empty request", 400, null);
  const groups = new Map<string, TrackRequestOut["items"]>();
  for (const item of req.items) {
    const state = inputText(item);
    const group = groups.get(state);
    if (group) group.push(item);
    else groups.set(state, [item]);
  }
  const answers = new Map<string, unknown>();
  const usageRows: unknown[] = [];
  for (const [state, items] of groups) {
    const questions: Record<string, unknown> = {};
    for (const item of items) questions[item.item_id] = systemoneQuestion(item);
    const payload = await postJson(
      opts.url,
      { model: ctx.model ?? bodyModel(req, ctx), state, questions },
      ctx,
      opts.provider,
      opts.bearer,
    );
    const body = unwrapSystemone(payload, opts.provider);
    const rows = body.answers;
    if (typeof rows !== "object" || rows === null) {
      throw new AdapterError(
        `${opts.provider} response missing answers: ${safeJson(body)}`,
        null,
        null,
      );
    }
    for (const [name, row] of Object.entries(rows)) answers.set(name, row);
    usageRows.push(body.usage);
  }
  return {
    model_id: req.model_id,
    compute_ms: 0, // hosted: measured client-side by the bench, not here
    usage: usageRows.length === 1 ? (usageRows[0] ?? null) : mergeUsage(usageRows),
    results: req.items.map((item) => {
      const mapped = mapAnswerRow(answers.get(item.item_id));
      return { item_id: item.item_id, ...mapped };
    }),
  };
}
