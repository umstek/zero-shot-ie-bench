// The TypeSafe "System One" wire shared by the hosted decision adapters
// (typesafe.systemone, fastino.systemone, workers-ai.clef) —
// engines/jev_client.py is the contract: POST {model, state, questions}
// with Bearer auth; answer rows come back keyed by question name as
//   {choice: {pick, probabilities}} | {noul: number} | {score: number}
// OpenRouter's /systemone route answers a choice with the picked label as a
// sibling string and the distribution keyed by label:
//   {choice: "label", probabilities: {label: p, …}, confidence: p}
// Its `confidence` is a quantity of the route's own, not the picked label's
// probability, and is not recorded.
// Cloudflare's /ai/run wraps the payload in the REST v4 envelope
// ({success, result: {model, answers, usage}}), so the unwrap tolerates
// both flat and wrapped responses (jev_client.ask unwraps `result` when
// `answers` is not top-level).
// The calibration check rides the lake's pure subpath on purpose: this module
// is loaded by the browser tryer (apps/cloud), and the package's main entry
// brings the filesystem loader with it.
import { optionDistribution } from "@zsib/lake/calibration";
import type { TrackRequestOut, TrackResponseOut } from "@zsib/schema";
import { type AdapterContext, AdapterError } from "./types.ts";
import { bodyModel, inputState, mergeUsage, postJson, safeJson } from "./wire.ts";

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
export function systemoneQuestion(item: TrackItem, describe = false): unknown {
  const q = item.question as
    | {
        type?: string;
        options?: string[];
        instructions?: string;
        criteria?: Record<string, string>;
      }
    | undefined;
  if (q?.type === "choice" && q.options) {
    return {
      type: "choice",
      instructions: q.instructions ?? "Choose the best option.",
      criteria: Object.fromEntries(
        q.options.map((option) => [option, q.criteria?.[option] ?? (describe ? option : null)]),
      ),
    };
  }
  return item.question;
}

type AnswerRow = {
  choice?: string | { pick?: string; probabilities?: number[] };
  /** option probabilities: the TypeSafe wire's option-aligned list, or — on
   *  OpenRouter's decisions route — keyed by option label */
  probabilities?: number[] | Record<string, number>;
  noul?: unknown;
  score?: unknown;
  /** "refusal" when the model declines, with no answer beside it */
  type?: unknown;
};

/** the options a choice question asked for (null for any other question) */
function choiceOptions(item: TrackItem): string[] | null {
  const q = item.question as { type?: string; options?: string[] } | undefined;
  return q?.type === "choice" && q.options && q.options.length > 0 ? q.options : null;
}

function finite(n: unknown): number | null {
  return typeof n === "number" && Number.isFinite(n) ? n : null;
}

/** RunItem.prob is the picked option's own probability and RunItem.probs the
 *  labelled distribution. A map on the wire is kept only when it is a
 *  complete distribution over the requested options (optionDistribution) —
 *  a partial or unnormalized one yields neither — and prob is read from the
 *  picked label's entry in it, never from a maximum or a separate confidence.
 *  An unlabelled list (the TypeSafe wire) only tells the maximum. */
export function choiceProbabilities(
  pick: string | null,
  row: Pick<AnswerRow, "probabilities">,
  options: readonly string[] | null,
): { prob: number | null; probs?: Record<string, number> } {
  if (pick === null || (options && !options.includes(pick))) return { prob: null };
  const raw = row.probabilities;
  if (typeof raw === "object" && raw !== null && !Array.isArray(raw)) {
    const labelled = optionDistribution(raw, options);
    const own = labelled && Object.hasOwn(labelled, pick) ? (labelled[pick] ?? null) : null;
    return { prob: own, ...(labelled ? { probs: labelled } : {}) };
  }
  const list = raw;
  if (Array.isArray(list) && list.length > 0) return { prob: finite(Math.max(...list)) };
  return { prob: null };
}

export function mapAnswerRow(answer: unknown, options: readonly string[] | null): MappedAnswer {
  const row = answer as AnswerRow | undefined;
  if (typeof row?.choice === "string") {
    // the v0 readers (jev_client/bench) read answers[name].choice directly
    // as the picked option string
    const { prob, probs } = choiceProbabilities(row.choice, row, options);
    return { prediction: row.choice, prob, ...(probs ? { probs } : {}), error: null };
  }
  if (row && typeof row.choice === "object" && row.choice !== null) {
    const pick = typeof row.choice.pick === "string" ? row.choice.pick : null;
    const { prob, probs } = choiceProbabilities(
      pick,
      { probabilities: row.choice.probabilities ?? row.probabilities },
      options,
    );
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
    error:
      answer === undefined
        ? "no answer for item"
        : row?.type === "refusal"
          ? "model refused"
          : "unrecognized answer row",
  };
}

/** One yes/no question per option, for scorers that reject choice questions.
 *  They share the state, so they ride one request. `criteria` must stay
 *  absent: Span rejects an explicit null. */
export function noulQuestions(
  name: string,
  options: readonly string[],
  described: { instructions?: string; criteria?: Record<string, string> } = {},
): Record<string, unknown> {
  return Object.fromEntries(
    options.map((option, i) => [
      `${name}__${i}`,
      {
        type: "noul",
        instructions: described.criteria?.[option]
          ? `${described.instructions ?? ""} Is it "${option}" (${described.criteria[option]})?`.trim()
          : `${described.instructions ?? ""} Is the best label for this text "${option}"?`.trim(),
      },
    ]),
  );
}

/** The highest yes-probability wins. The scores are independent, not a
 *  distribution over the options, so no prob is recorded. */
export function pickNoul(rows: readonly unknown[], options: readonly string[]): MappedAnswer {
  if (rows.some((row) => (row as AnswerRow | undefined)?.type === "refusal"))
    return { prediction: null, prob: null, error: "model refused" };
  const scores = rows.map((row) => finite((row as AnswerRow | undefined)?.noul));
  let best = 0;
  for (const [i, score] of scores.entries()) {
    if (score === null)
      return { prediction: null, prob: null, error: `no yes/no answer for ${options[i]}` };
    if (score > (scores[best] ?? 0)) best = i;
  }
  return { prediction: options[best] ?? null, prob: null, error: null };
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
  opts: {
    url: string;
    bearer: string | undefined;
    provider: string;
    store?: false;
    headers?: () => Record<string, string>;
  },
): Promise<TrackResponseOut> {
  if (req.items.length === 0) throw new AdapterError("empty request", 400, null);
  const groups = new Map<string, { state: string | unknown[]; items: TrackRequestOut["items"] }>();
  for (const item of req.items) {
    const state = inputState(item);
    const key = JSON.stringify(state);
    const group = groups.get(key);
    if (group) group.items.push(item);
    else groups.set(key, { state, items: [item] });
  }
  const answers = new Map<string, unknown>();
  const usageRows: unknown[] = [];
  const served = new Set<string>();
  for (const { state, items } of groups.values()) {
    const questions: Record<string, unknown> = {};
    for (const item of items) {
      const options = ctx.params?.choice_as_noul ? choiceOptions(item) : null;
      const asked = options
        ? noulQuestions(item.item_id, options, item.question as object)
        : { [item.item_id]: systemoneQuestion(item, ctx.params?.label_descriptions) };
      for (const [name, question] of Object.entries(asked)) {
        // An item called "a__0" would take the answer meant for option 0 of "a".
        if (Object.hasOwn(questions, name))
          throw new AdapterError(`question name ${name} is used twice`, 400, null);
        questions[name] = question;
      }
    }
    const payload = await postJson(
      opts.url,
      {
        model: ctx.model ?? bodyModel(req, ctx),
        state: ctx.params?.conversation ? [{ role: "user", content: state }] : state,
        questions,
        store: opts.store,
      },
      ctx,
      opts.provider,
      opts.bearer,
      opts.headers?.(),
    );
    const body = unwrapSystemone(payload, opts.provider);
    if (typeof body.model === "string") served.add(body.model);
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
    ...(served.size === 1 ? { served_version: [...served][0] } : {}),
    compute_ms: 0, // hosted: measured client-side by the bench, not here
    usage: usageRows.length === 1 ? (usageRows[0] ?? null) : mergeUsage(usageRows),
    results: req.items.map((item) => {
      const options = choiceOptions(item);
      const mapped =
        ctx.params?.choice_as_noul && options
          ? pickNoul(
              options.map((_, i) => answers.get(`${item.item_id}__${i}`)),
              options,
            )
          : mapAnswerRow(answers.get(item.item_id), options);
      return { item_id: item.item_id, ...mapped };
    }),
  };
}
