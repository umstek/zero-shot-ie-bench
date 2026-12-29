import type { TrackResponseOut } from "@zsib/schema";
import { choiceProbabilities } from "./systemone.ts";
import { type Adapter, type AdapterContext, AdapterError } from "./types.ts";
import { inputText, mergeUsage, postJson } from "./wire.ts";

type Row = TrackResponseOut["results"][number];
type Answer = Pick<Row, "prediction" | "prob" | "error">;
type Query = {
  type?: string;
  options?: string[];
  instructions?: string;
  criteria?: Record<string, string>;
};
type Call = (text: string, labels: string[], question: Query) => unknown;

// One document per request. A malformed response should never count as
// an empty entity set or as a confident negative answer.
function perItem(
  id: string,
  type: string,
  run: (ctx: AdapterContext) => {
    request: Call;
    parse: (payload: unknown, labels: string[], text: string) => Answer;
  },
): Adapter {
  return {
    id,
    async send(req, ctx) {
      if (!req.items.length) throw new AdapterError("empty request", 400, null);
      const { request, parse } = run(ctx);
      const results: Row[] = [];
      const usage = [];
      for (const item of req.items) {
        const q = item.question as Query;
        if (q?.type !== type || !q.options?.length)
          throw new AdapterError(`${id} requires ${type}`, 400, null);
        const text = inputText(item);
        const payload = await request(text, q.options, q);
        usage.push((payload as { usage?: unknown } | null)?.usage);
        results.push({ item_id: item.item_id, ...parse(payload, q.options, text) });
      }
      return { model_id: req.model_id, results, usage: mergeUsage(usage), compute_ms: 0 };
    },
  };
}

function choice(label: unknown, options: string[], pairs: [string, number][]): Answer {
  if (
    typeof label !== "string" ||
    !options.includes(label) ||
    pairs.length !== new Set(pairs.map(([k]) => k)).size
  ) {
    return { prediction: null, prob: null, error: "invalid choice response" };
  }
  return {
    prediction: label,
    ...choiceProbabilities(label, { probabilities: Object.fromEntries(pairs) }, options),
    error: null,
  };
}

const openai = perItem("openai.decisions", "choice", (ctx) => ({
  request: (input, labels, { instructions, criteria }) =>
    postJson(
      ctx.baseUrl,
      {
        model: ctx.endpoint,
        input,
        questions: [
          {
            name: "answer",
            type: "choice",
            instructions: instructions ?? "Choose the best option.",
            choices: labels.map((value) => ({ value, description: criteria?.[value] ?? value })),
          },
        ],
      },
      ctx,
      "openai",
      ctx.auth.OPENAI_API_KEY,
    ),
  parse(payload, options) {
    const answer = (
      payload as {
        answers?: Array<{
          name: string;
          type: string;
          choice?: string;
          probabilities?: Array<{ value: string; probability: number }>;
        }>;
      } | null
    )?.answers?.[0];
    if (answer?.type !== "choice" || answer.name !== "answer")
      return {
        prediction: null,
        prob: null,
        error: answer?.type === "refusal" ? "decision refused" : "missing choice",
      };
    return choice(
      answer.choice,
      options,
      answer.probabilities?.map((p) => [p.value, p.probability]) ?? [],
    );
  },
}));

const hf = perItem("huggingface.classify", "choice", (ctx) => ({
  request: (inputs, labels) =>
    postJson(
      `${ctx.baseUrl}/${ctx.endpoint}`,
      { inputs, parameters: { candidate_labels: labels, multi_label: false } },
      ctx,
      "huggingface",
      ctx.auth.HF_TOKEN,
    ),
  parse(payload, options) {
    if (
      !Array.isArray(payload) ||
      payload.length !== options.length ||
      !payload.every(
        (row) =>
          options.includes(row?.label) &&
          Number.isFinite(row.score) &&
          row.score >= 0 &&
          row.score <= 1,
      )
    )
      throw new AdapterError("invalid classification response", null, null);
    const best = payload.reduce((a, b) => (a.score >= b.score ? a : b));
    return choice(
      best.label,
      options,
      payload.map((row) => [row.label, row.score]),
    );
  },
}));

const extract = perItem("knowledgator.extract", "ner-labels", (ctx) => ({
  request: (text, entities) =>
    postJson(ctx.baseUrl, { text, entities, threshold: 0.5 }, ctx, "knowledgator", undefined, {
      "KnowledgatorAPI-Key": ctx.auth.KNOWLEDGATOR_API_KEY ?? "",
    }),
  parse(payload, labels, text) {
    const rows = (payload as { outputs?: unknown[] } | null)?.outputs;
    if (!Array.isArray(rows)) throw new AdapterError("missing Extract-it outputs", null, null);
    const chars = Array.from(text);
    const spans = rows.map((row) => {
      const r = row as { start: number; end: number; entity: string; span: string };
      if (
        !Number.isInteger(r?.start) ||
        !Number.isInteger(r.end) ||
        r.start < 0 ||
        r.end <= r.start ||
        r.end > chars.length ||
        !labels.includes(r.entity) ||
        chars.slice(r.start, r.end).join("") !== r.span
      )
        throw new AdapterError("invalid Extract-it span", null, null);
      return [r.start, r.end, r.entity];
    });
    return { prediction: spans, prob: null, error: null };
  },
}));

export const specializedAdapters = [openai, hf, extract];
