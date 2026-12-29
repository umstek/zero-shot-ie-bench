import { type Adapter, AdapterError } from "./types.ts";
import { inputText, mergeUsage, postJson } from "./wire.ts";

/** Softmax over the returned relevance scores, read at `at` — the rerank
 *  endpoint reports bare relevance scores, not calibrated probabilities,
 *  so the confidence is this argmax's share of the exp mass (rows the
 *  endpoint omitted are left out of the denominator). */
function softmaxAt(scores: Map<number, number>, at: number): number | null {
  const target = scores.get(at);
  if (target === undefined) return null;
  let max = Number.NEGATIVE_INFINITY;
  for (const score of scores.values()) max = Math.max(max, score);
  let sum = 0;
  for (const score of scores.values()) sum += Math.exp(score - max);
  return Math.exp(target - max) / sum;
}

// Rerankers are used as classifiers. Preserve the established OpenRouter
// scoring rule, but require complete rankings on the new contracts.
type RankRow = { index?: number; id?: number; relevance_score?: number; score?: number };
type RankResponse = {
  results?: RankRow[];
  data?: RankRow[];
  usage?: unknown;
  result?: { response?: RankRow[] };
  success?: boolean;
};

function ranker(provider: string, key: string, path = "/rerank"): Adapter {
  return {
    id: `${provider}.rerank`,
    async send(req, ctx) {
      if (!req.items.length) throw new AdapterError("empty request", 400, null);
      const results = [];
      const usage = [];
      for (const item of req.items) {
        const q = item.question as {
          type?: string;
          options?: string[];
          criteria?: Record<string, string>;
        };
        if (q?.type !== "choice" || !q.options?.length) {
          results.push({
            item_id: item.item_id,
            prediction: null,
            prob: null,
            error: `${provider}.rerank needs a choice question`,
          });
          continue;
        }
        const query = inputText(item);
        const model = ctx.endpoint || req.model_id;
        // a described label is ranked as "label: description"
        const documents = q.options.map((o) => (q.criteria?.[o] ? `${o}: ${q.criteria[o]}` : o));
        let url = ctx.baseUrl + path;
        let body: unknown = { model, query, documents };
        if (provider === "mixedbread") {
          body = { model, query, input: documents, top_k: documents.length };
        } else if (provider === "workers-ai") {
          const account = ctx.auth.CLOUDFLARE_ACCOUNT_ID;
          if (!account) throw new AdapterError("missing Cloudflare account", 400, null);
          url = `${ctx.baseUrl}/accounts/${encodeURIComponent(account)}/ai/run/${model}`;
          body = { query, contexts: documents.map((text) => ({ text })), top_k: documents.length };
        } else if (provider !== "openrouter") {
          body = {
            model,
            query,
            documents,
            ...(provider === "voyageai"
              ? { top_k: documents.length }
              : { top_n: documents.length }),
          };
        }
        const payload = (await postJson(
          url,
          body,
          ctx,
          provider,
          ctx.auth[key],
        )) as RankResponse | null;
        const rows = payload?.result?.response ?? payload?.results ?? payload?.data;
        usage.push(payload?.usage);
        const scores = new Map<number, number>();
        let invalid = payload?.success === false;
        for (const row of Array.isArray(rows) ? rows : []) {
          const index = row?.index ?? row?.id;
          const score = row?.relevance_score ?? row?.score;
          if (
            index == null ||
            !Number.isInteger(index) ||
            index < 0 ||
            index >= documents.length ||
            score == null ||
            !Number.isFinite(score) ||
            scores.has(index)
          ) {
            invalid = true;
            break;
          }
          scores.set(index, score);
        }
        if (
          invalid ||
          !scores.size ||
          (provider !== "openrouter" && scores.size !== documents.length)
        ) {
          results.push({
            item_id: item.item_id,
            prediction: null,
            prob: null,
            error: "rerank response missing results or invalid ranking",
          });
          continue;
        }
        let best = -1;
        for (const [index, score] of scores)
          if (score > (scores.get(best) ?? -Infinity)) best = index;
        results.push({
          item_id: item.item_id,
          prediction: q.options[best] ?? null,
          prob: softmaxAt(scores, best),
          error: null,
        });
      }
      return { model_id: req.model_id, results, compute_ms: 0, usage: mergeUsage(usage) };
    },
  };
}
export const rerank = ranker("openrouter", "OPENROUTER_API_KEY");
export const rerankAdapters = [
  ranker("jina", "JINA_API_KEY"),
  ranker("mixedbread", "MXBAI_API_KEY", "/reranking"),
  ranker("workers-ai", "CLOUDFLARE_AUTH_TOKEN"),
  ranker("cohere", "COHERE_API_KEY"),
  ranker("voyageai", "VOYAGE_API_KEY"),
];
