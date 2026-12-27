import { expect, test } from "bun:test";
import { type AdapterContext, getAdapter } from "../src/providers/index.ts";

const options = ["yes", "no"];
const question = { type: "choice", options };
const answer = {
  type: "choice",
  choice: "yes",
  probabilities: { yes: 0.65, no: 0.35 },
  confidence: 0.15,
};
const input = { text: "🏠 Köln" };
const ctx: AdapterContext = { baseUrl: "https://api.test/v1", endpoint: "vendor/model", auth: {} };

async function send(
  id: string,
  payload: unknown,
  overrides: Partial<AdapterContext> = {},
  q: unknown = question,
) {
  const calls: Array<{ url: string; body: Record<string, unknown>; headers: Headers }> = [];
  const fetchImpl = (async (url: string, init: RequestInit) => {
    calls.push({ url, body: JSON.parse(String(init.body)), headers: new Headers(init.headers) });
    return Response.json(payload);
  }) as unknown as typeof fetch;
  const response = await getAdapter(id).send(
    { model_id: "test", items: [{ item_id: "q", input, question: q }] },
    { ...ctx, ...overrides, fetchImpl },
  );
  const call = calls[0];
  if (!call) throw new Error("missing request");
  return { ...call, row: response.results[0] };
}

test("OpenRouter Decisions uses the versioned path and preserves label probabilities", async () => {
  const { url, body, row } = await send(
    "openrouter.decisions",
    { answers: { q: answer } },
    { params: { label_descriptions: true } },
  );
  expect(url).toBe("https://api.test/v1/decisions");
  expect(body).toMatchObject({ questions: { q: { criteria: { yes: "yes", no: "no" } } } });
  expect(row).toMatchObject({ prediction: "yes", prob: 0.65 });
});

test("direct providers use their own keys and validate regional hosts", async () => {
  const data = { answers: { q: answer } };
  const vercel = await send("vercel.systemone", data, {
    auth: { AI_GATEWAY_API_KEY: "gateway", OPENROUTER_API_KEY: "other" },
  });
  expect(vercel.headers.get("authorization")).toBe("Bearer gateway");
  expect(vercel.body).not.toHaveProperty("store");
  const regional = {
    DASHSCOPE_REGION: "cn-beijing",
    DASHSCOPE_WORKSPACE_ID: "ws-1",
    DASHSCOPE_API_KEY: "key",
  };
  const ali = await send("bailian.systemone", data, { auth: regional });
  expect(ali.url).toBe("https://ws-1.cn-beijing.maas.aliyuncs.com/compatible-mode/v1/systemone");
  await expect(
    send("bailian.systemone", data, {
      auth: { ...regional, DASHSCOPE_WORKSPACE_ID: "other/path" },
    }),
  ).rejects.toThrow("workspace");
  const ms = await send("foundry.systemone", data, {
    auth: {
      AZURE_FOUNDRY_RESOURCE: "test",
      AZURE_DECISION_DEPLOYMENT: "prod",
      AZURE_FOUNDRY_API_KEY: "key",
    },
  });
  expect(ms.headers.get("api-key")).toBe("key");
  expect(ms.headers.has("authorization")).toBe(false);
  expect(ms.body.model).toBe("prod");
  const operationId = crypto.randomUUID();
  const direct = await send("djev.request", data, { operationId });
  const retry = await send("djev.request", data, { operationId });
  expect(direct.headers.get("prefer")).toBe("low-latency");
  expect(direct.headers.get("x-djev-operation-id")).toBe(`${operationId}_0`);
  expect(retry.headers.get("x-djev-operation-id")).toBe(direct.headers.get("x-djev-operation-id"));
  expect(direct.headers.has("idempotency-key")).toBe(false);
});

test("Snowflake binds the document outside the statement", async () => {
  const { body, row } = await send(
    "snowflake.decision",
    { data: [[JSON.stringify({ answers: { answer } })]] },
    {
      auth: { SNOWFLAKE_ACCOUNT: "org-account", SNOWFLAKE_PAT: "key", SNOWFLAKE_WAREHOUSE: "dev" },
    },
  );
  expect(body.statement).not.toContain(input.text);
  expect(JSON.stringify(body.bindings)).toContain(input.text);
  expect(row?.prob).toBe(0.65);
  await expect(
    send(
      "snowflake.decision",
      { data: [["malformed"]] },
      {
        auth: { SNOWFLAKE_ACCOUNT: "org-account" },
      },
    ),
  ).rejects.toThrow("invalid JSON");
});

test("OpenAI choice and HF single-label probabilities stay keyed by label", async () => {
  const pairs = [
    { value: "no", probability: 0.35 },
    { value: "yes", probability: 0.65 },
  ];
  const open = await send("openai.decisions", {
    answers: [{ ...answer, name: "answer", probabilities: pairs }],
  });
  expect(open.body.input).toBe(input.text);
  expect(open.row).toMatchObject({ prob: 0.65, probs: answer.probabilities });
  const described = await send(
    "openai.decisions",
    { answers: [{ ...answer, name: "answer", probabilities: pairs }] },
    {},
    { ...question, instructions: "Is it warm?", criteria: { yes: "Above 20 °C", no: "Below" } },
  );
  expect(described.body.questions).toMatchObject([
    {
      instructions: "Is it warm?",
      choices: [
        { value: "yes", description: "Above 20 °C" },
        { value: "no", description: "Below" },
      ],
    },
  ]);
  const refusal = await send("openai.decisions", {
    answers: [{ name: "answer", type: "refusal" }],
  });
  expect(refusal.row?.error).toBe("decision refused");
  const hf = await send(
    "huggingface.classify",
    pairs.map((p) => ({ label: p.value, score: p.probability })),
  );
  await expect(send("huggingface.classify", [{ label: "yes", score: 1 }])).rejects.toThrow(
    "invalid classification",
  );
  expect(hf.body.parameters).toEqual({ candidate_labels: options, multi_label: false });
  expect(hf.row).toMatchObject({ prediction: "yes", prob: 0.65 });
});

test("rerankers map all returned indexes and reject incomplete scores", async () => {
  const scores = [
    { index: 1, relevance_score: 0.7 },
    { index: 0, relevance_score: 0.1 },
  ];
  for (const id of ["jina", "cohere", "voyageai", "mixedbread", "workers-ai"]) {
    const payload =
      id === "workers-ai"
        ? {
            success: true,
            result: { response: scores.map((r) => ({ id: r.index, score: r.relevance_score })) },
          }
        : id === "mixedbread"
          ? { data: scores.map((r) => ({ index: r.index, score: r.relevance_score })) }
          : id === "voyageai"
            ? { data: scores }
            : { results: scores };
    const { row, body } = await send(`${id}.rerank`, payload, {
      auth: { CLOUDFLARE_ACCOUNT_ID: "account" },
    });
    expect(row?.prediction).toBe("no");
    expect(row?.prob).toBeCloseTo(0.64566, 4);
    expect(body.query).toBe(input.text);
    if (id === "mixedbread") expect(body.input).toEqual(options);
    if (id === "workers-ai") expect(body.contexts).toEqual(options.map((text) => ({ text })));
  }
  expect((await send("jina.rerank", { results: scores.slice(0, 1) })).row?.error).toBeTruthy();
});

test("Extract-it validates half-open Unicode spans and uses a custom auth header", async () => {
  const q = { type: "ner-labels", options: ["place"] };
  const entity = { entity: "place", span: "Köln", start: 2, end: 6 };
  const { headers, row } = await send(
    "knowledgator.extract",
    { outputs: [entity] },
    { auth: { KNOWLEDGATOR_API_KEY: "key" } },
    q,
  );
  expect(headers.get("KnowledgatorAPI-Key")).toBe("key");
  expect(row?.prediction).toEqual([[2, 6, "place"]]);
  await expect(
    send("knowledgator.extract", { outputs: [{ ...entity, end: 5 }] }, {}, q),
  ).rejects.toThrow("span");
});

test("typed extractions retain evidence and reject missing fields", async () => {
  const q = { type: "typed-extract", fields: { city: { type: "text" } } };
  const answers = { city: { value: "Köln", span: [2, 6], p_null: 0.01 } };
  const cf = await send(
    "workers-ai.extract",
    { success: true, result: { answers } },
    { endpoint: "@cf/cloudflare/clairic-flash", auth: { CLOUDFLARE_ACCOUNT_ID: "account" } },
    q,
  );
  expect(cf.body.model).toBe("clairic-flash");
  expect(cf.row?.prediction).toEqual(answers);
  const or = await send("openrouter.extractions", { answers }, {}, q);
  expect(or.url).toBe("https://api.test/api/alpha/extractions");
  expect(or.body.fields).toEqual(q.fields);
  await expect(send("openrouter.extractions", { answers: {} }, {}, q)).rejects.toThrow(
    "Incomplete",
  );
});
