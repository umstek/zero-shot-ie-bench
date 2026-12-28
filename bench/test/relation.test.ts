import { expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { parse } from "yaml";
import { chat } from "../src/providers/fastino.ts";
import { runScorer } from "../src/tracks/index.ts";
import { parseFacts, scoreRelation } from "../src/tracks/relation/scorer.ts";

const KINDS = ["employer", "founded by"];
const GOLD = [["Ada", "employer", "Acme"]];

test("every fact must be found, in the right order, with nothing added", () => {
  const right = (p: unknown, gold: unknown = GOLD) => scoreRelation(p, gold, KINDS).correct;
  expect(right([["Ada", "employer", "Acme"]])).toBe(true);
  expect(right([["Acme", "employer", "Ada"]])).toBe(false);
  expect(right([["Ada", "founded by", "Acme"]])).toBe(false);
  expect(right([...GOLD, ["Acme", "founded by", "Ada"]])).toBe(false);
  expect(right([])).toBe(false);
  expect(right([], [])).toBe(true);
  // an answer that failed is not the same as "no facts"
  expect(right(null, [])).toBe(false);
  expect(right([{ head: "Ada" }], [])).toBe(false);
  expect(() => scoreRelation([], [["Ada", "typo", "Acme"]], KINDS)).toThrow();
});

test("the row shapes of every runner are read the same way", () => {
  const kinds = new Set(KINDS);
  const rows = [
    { head: "Ada", relation: "employer", tail: "Acme", score: 0.9 },
    { subject: { text: "Ada" }, relation: "employer", object: { text: "Acme" } },
    ["Ada", "employer", "Acme"],
    ["Ada", "country", "France"], // not asked for
  ];
  expect(parseFacts(rows, kinds)).toEqual([["Ada", "employer", "Acme"]]);
});

test("Fastino is asked in its documented form and its pairs are read", async () => {
  let sent: Record<string, unknown> = {};
  let content: unknown = {
    relation_extraction: { employer: [{ head: { text: "Ada" }, tail: { text: "Acme" } }] },
  };
  const ask = () =>
    chat.send(
      {
        model_id: "m",
        items: [
          {
            item_id: "a",
            input: { text: "Ada works for Acme." },
            question: {
              type: "relation-labels",
              options: KINDS,
              criteria: { employer: "a person works for a company" },
              entity_labels: ["person"],
            },
          },
        ],
      } as never,
      {
        baseUrl: "https://x.test",
        auth: { FASTINO_API_KEY: "test" },
        endpoint: "m",
        fetchImpl: (async (_: unknown, init?: RequestInit) => {
          sent = JSON.parse(String(init?.body));
          return Response.json({ choices: [{ message: { content: JSON.stringify(content) } }] });
        }) as unknown as typeof fetch,
      },
    );
  expect((await ask()).results[0]?.prediction).toEqual(GOLD);
  expect(sent.schema).toEqual({
    entities: [{ name: "person", description: "person" }],
    relations: {
      employer: { description: "a person works for a company" },
      "founded by": { description: "founded by" },
    },
  });
  content = { relation_extraction: { employer: [["Ada", "Acme"]] } };
  expect((await ask()).results[0]?.error).toContain("not a pair");
  content = {};
  expect((await ask()).results[0]?.error).toContain("missing");
});

test("every drafted fact uses names that stand in its text", () => {
  const file = join(import.meta.dir, "../../suites/relation/links-v2/draft.yaml");
  const { relations, texts, entity_labels } = parse(readFileSync(file, "utf8"));
  const options = Object.keys(relations);
  expect(entity_labels.length).toBeGreaterThan(1);
  for (const [id, text, gold] of texts) {
    for (const [head, kind, tail] of gold) {
      expect(text, id).toContain(head);
      expect(text, id).toContain(tail);
      expect(options, id).toContain(kind);
    }
    const item = { item_id: id, input: { text }, question: { type: "relation-labels", options } };
    expect(runScorer("relation", { prediction: gold }, { ...item, gold } as never).correct).toBe(
      true,
    );
  }
});
