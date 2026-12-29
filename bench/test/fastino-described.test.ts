import { afterEach, expect, test } from "bun:test";
import { chat } from "../src/providers/fastino";
import type { AdapterContext } from "../src/providers/types";

const realFetch = globalThis.fetch;
afterEach(() => {
  globalThis.fetch = realFetch;
});

const question = {
  type: "choice",
  options: ["approve", "deny"],
  instructions: "What does the policy say?",
  criteria: { approve: "Allowed", deny: "Refused" },
};

async function ask(params: Record<string, unknown> | undefined, answer: unknown) {
  let sent: { schema?: unknown } = {};
  globalThis.fetch = (async (_url: unknown, init?: RequestInit) => {
    sent = JSON.parse(String(init?.body));
    const content = JSON.stringify({ classification: answer });
    return Response.json({ choices: [{ message: { content } }] });
  }) as unknown as typeof fetch;
  const req = { model_id: "m", items: [{ item_id: "a", input: { text: "x" }, question }] };
  const ctx = { baseUrl: "https://x.test", auth: { FASTINO_API_KEY: "k" }, params };
  const out = await chat.send(req as never, ctx as unknown as AdapterContext);
  return { schema: sent.schema, prediction: out.results[0]?.prediction };
}

test("sends the question and label rules only where the model accepts them", async () => {
  const full = await ask({ label_descriptions: true }, { value: "deny", confidence: 0.9 });
  expect(full.prediction).toBe("deny");
  expect(full.schema).toEqual({
    version: 3,
    tasks: {
      classification: {
        labels: question.criteria,
        min_labels: 1,
        max_labels: 1,
        instruction: question.instructions,
      },
    },
    constraints: [],
  });
  const plain = await ask(undefined, { label: "approve", confidence: 0.9 });
  expect(plain.prediction).toBe("approve");
  expect(plain.schema).toEqual({
    classifications: [
      { task: "classification", labels: question.options, multi_label: false, top_k: 1 },
    ],
  });
});
