import { mapAnswerRow, systemoneQuestion } from "./systemone.ts";
import { type Adapter, AdapterError } from "./types.ts";
import { inputText } from "./wire.ts";

// The SQL API may accept a statement asynchronously. Poll its handle on
// the original account instead of re-submitting the metered statement.
export const snowflake: Adapter = {
  id: "snowflake.decision",
  async send(req, ctx) {
    const account = ctx.auth.SNOWFLAKE_ACCOUNT ?? "";
    if (!/^[a-zA-Z0-9-]+$/.test(account))
      throw new AdapterError("Invalid Snowflake account", 400, null);
    if (!req.items.length) throw new AdapterError("empty request", 400, null);
    const url = `https://${account}.snowflakecomputing.com/api/v2/statements`;
    const headers = {
      Authorization: `Bearer ${ctx.auth.SNOWFLAKE_PAT}`,
      "X-Snowflake-Authorization-Token-Type": "PROGRAMMATIC_ACCESS_TOKEN",
      "Content-Type": "application/json",
      Accept: "application/json",
      "User-Agent": "zsib/1.0",
    };
    const results = [];
    for (const item of req.items) {
      const q = item.question as { type: string; options?: string[] };
      if (q?.type !== "choice" || !q.options)
        throw new AdapterError("Expected a choice", 400, null);
      const prompt = {
        state: inputText(item),
        questions: { answer: systemoneQuestion(item, true) },
      };
      const body = JSON.stringify({
        statement: "SELECT AI_COMPLETE(model => 'snowflake-decision', prompt => ?)",
        warehouse: ctx.auth.SNOWFLAKE_WAREHOUSE,
        timeout: 60,
        bindings: { "1": { type: "TEXT", value: JSON.stringify(prompt) } },
      });
      const call = ctx.fetchImpl ?? fetch;
      try {
        let res = await call(url, { method: "POST", headers, body });
        for (let i = 0; res.status === 202 && i < 60; i++) {
          const { statementHandle } = (await res.json()) as { statementHandle: string };
          if (!statementHandle)
            throw new AdapterError("Missing Snowflake statement handle", null, null);
          await new Promise((resolve) => setTimeout(resolve, 1000));
          res = await call(`${url}/${encodeURIComponent(statementHandle)}`, { headers });
        }
        if (res.status !== 200)
          throw new AdapterError(`Snowflake statement HTTP ${res.status}`, null, null);
        const json = (await res.json()) as { data?: string[][] };
        const cell = json.data?.[0]?.[0];
        if (!cell) throw new AdapterError("Missing Snowflake result", null, null);
        const parsed = JSON.parse(cell);
        results.push({
          item_id: item.item_id,
          ...mapAnswerRow(parsed?.answers?.answer, q.options),
        });
      } catch (err) {
        if (err instanceof AdapterError) throw err;
        // Let the CLI record this item and continue without retrying the SQL.
        throw new AdapterError("Snowflake request failed or returned invalid JSON", null, null);
      }
    }
    return { model_id: req.model_id, results, compute_ms: 0, usage: null };
  },
};
