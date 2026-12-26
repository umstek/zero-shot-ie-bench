// Raw typed fields only. These answers retain value, span, p_null and
// confidence for a future scorer. They are not NER triples or choices.
import { type Adapter, AdapterError } from "./types.ts";
import { inputText, mergeUsage, postJson } from "./wire.ts";

function extractor(workers: boolean): Adapter {
  const id = workers ? "workers-ai.extract" : "openrouter.extractions";
  return {
    id,
    async send(req, ctx) {
      const account = ctx.auth.CLOUDFLARE_ACCOUNT_ID;
      if (workers && !account) throw new AdapterError("Missing Cloudflare account", 400, null);
      const url = workers
        ? `${ctx.baseUrl}/accounts/${encodeURIComponent(account ?? "")}/ai/run/${ctx.endpoint}`
        : new URL("/api/alpha/extractions", ctx.baseUrl).href;
      const key = workers ? ctx.auth.CLOUDFLARE_AUTH_TOKEN : ctx.auth.OPENROUTER_API_KEY;
      const results = [];
      const usage = [];
      if (!req.items.length) throw new AdapterError("empty request", 400, null);
      for (const item of req.items) {
        const q = item.question as { type: string; fields?: Record<string, unknown> };
        if (q?.type !== "typed-extract" || !q.fields || !Object.keys(q.fields).length)
          throw new AdapterError("Expected typed-extract fields", 400, null);
        const payload = (await postJson(
          url,
          {
            model: workers ? ctx.endpoint.split("/").at(-1) : ctx.endpoint,
            state: inputText(item),
            fields: q.fields,
          },
          ctx,
          id,
          key,
        )) as { success?: boolean; result?: unknown } | null;
        const data = (workers ? payload?.result : payload) as
          | { answers?: Record<string, unknown>; usage?: unknown }
          | undefined;
        const answers = data?.answers;
        if (
          payload?.success === false ||
          !answers ||
          !Object.keys(q.fields).every((k) => Object.hasOwn(answers, k))
        )
          throw new AdapterError("Incomplete typed extraction response", null, null);
        results.push({ item_id: item.item_id, prediction: answers, prob: null, error: null });
        usage.push(data?.usage);
      }
      return { model_id: req.model_id, results, compute_ms: 0, usage: mergeUsage(usage) };
    },
  };
}
export const extractionAdapters = [extractor(true), extractor(false)];
