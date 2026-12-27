import { expect, test } from "bun:test";
import { checkDrafts } from "../../scripts/plan-v2.ts";
import { getAdapter } from "../src/providers/index.ts";
import { noulQuestions, systemoneQuestion } from "../src/providers/systemone.ts";
import { askedQuestion, describedQuestion } from "../src/tracks/wording.ts";

test("every choice item has a described wording that covers exactly its options", () => {
  const rows = checkDrafts().rows.filter((r) => typeof r.gold === "string");
  for (const r of rows.filter((r) => ["mixed", "contrast", "local"].includes(r.pool)))
    expect(Object.keys(describedQuestion(r.options).criteria)).toEqual(r.options);
  const hard = rows.filter((r) => r.pool.startsWith("hard"));
  expect(hard.map((r) => r.pool).filter((p) => p === "hard")).toHaveLength(48);
  for (const r of hard)
    expect(Object.keys(describedQuestion(r.options, true).criteria)).toEqual(r.options);
  expect(() => describedQuestion(["yes", "no"])).toThrow("no described wording");
});

test("the described wording reaches the wire; bare questions are unchanged", () => {
  const options = ["positive", "negative", "neutral"];
  const input = { text: "Fine.", images: [] };
  const described = describedQuestion(options);
  expect(systemoneQuestion({ item_id: "a", input, question: described })).toEqual({
    type: "choice",
    instructions: described.instructions,
    criteria: described.criteria,
  });
  const bare = { type: "choice" as const, options };
  expect(systemoneQuestion({ item_id: "a", input, question: bare })).toEqual({
    type: "choice",
    instructions: "Choose the best option.",
    criteria: { positive: null, negative: null, neutral: null },
  });
  const asked = Object.values(noulQuestions("a", options, described)) as { instructions: string }[];
  expect(asked[2]?.instructions).toContain("What is the overall sentiment of this text?");
  expect(asked[2]?.instructions).toContain("balanced evidence");
});

test("a reranker ranks the descriptions but answers with the bare label", async () => {
  const question = describedQuestion(["positive", "negative", "neutral"]);
  let sent: { documents?: string[] } = {};
  const response = await getAdapter("openrouter.rerank").send(
    { model_id: "m", items: [{ item_id: "a", input: { text: "Fine.", images: [] }, question }] },
    {
      baseUrl: "https://example.test",
      auth: { OPENROUTER_API_KEY: "k" },
      endpoint: "m",
      fetchImpl: (async (_url: unknown, init?: RequestInit) => {
        sent = JSON.parse(String(init?.body));
        return Response.json({ results: [{ index: 2, relevance_score: 0.9 }] });
      }) as unknown as typeof fetch,
    },
  );
  expect(sent.documents?.[2]).toStartWith("neutral: An objective fact");
  expect(response.results[0]?.prediction).toBe("neutral");
});

test("only the v2 decision suite gets the described wording", () => {
  const q = { type: "choice", options: ["negative", "positive", "neutral"] };
  expect(askedQuestion("decision/mixed-v2", q)).toEqual(describedQuestion(q.options));
  expect(askedQuestion("decision/mixed-pool", q)).toBe(q);
  expect(askedQuestion("ner/spans-v2", q)).toBe(q);
});
