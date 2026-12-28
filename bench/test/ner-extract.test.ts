import { expect, test } from "bun:test";
import { nerSpans } from "../src/providers/extract.ts";
import { systemone } from "../src/providers/openrouter.ts";

const TEXT = "📦 Priya Shah of Acme flew to Oslo. Shah left Oslo.";
const at = (word: string, from = 0) => {
  const start = [...TEXT.slice(0, TEXT.indexOf(word, from))].length;
  return [start, start + [...word].length];
};

test("keeps given positions and finds names returned without one", () => {
  const { prediction } = nerSpans(
    {
      person: { value: ["Shah", "Priya Shah"] },
      company: { value: ["Acme"], spans: [at("Acme")] },
      location: { value: ["Oslo", "Oslo", "Oslo"], spans: [null, null, null] },
    },
    ["person", "company", "location"],
    TEXT,
  );
  expect(prediction).toEqual([
    [...at("Priya Shah"), "person"],
    [...at("Acme"), "company"],
    [...at("Oslo"), "location"],
    [...at("Shah", TEXT.indexOf("Oslo")), "person"],
    [...at("Oslo", TEXT.indexOf("left")), "location"],
  ] as never);
});

test("a name that is not in the text is an error, not a silent drop", () => {
  const made = nerSpans({ person: { value: ["Ada"] } }, ["person"], TEXT);
  expect(made).toEqual({ prediction: null, error: "name not in the text: Ada" });
  // part of a longer word is not the name
  expect(nerSpans({ person: { value: ["Pri"] } }, ["person"], TEXT).error).toContain("Pri");
});

test("a decision model gets name questions on the extraction route", async () => {
  let url = "";
  const fetchImpl = (async (u: string) => {
    url = String(u);
    return Response.json({ answers: { person: { value: ["Shah"], spans: [[8, 12]] } } });
  }) as unknown as typeof fetch;
  const question = { type: "ner-labels", options: ["person"] };
  const out = await systemone.send(
    { model_id: "m", items: [{ item_id: "a", input: { text: TEXT }, question }] },
    {
      baseUrl: "https://openrouter.ai/api/v1",
      auth: { OPENROUTER_API_KEY: "k" },
      endpoint: "m",
      fetchImpl,
    },
  );
  expect(url).toBe("https://openrouter.ai/api/alpha/extractions");
  expect(out.results[0]?.prediction).toEqual([[8, 12, "person"]]);
});

test("a loose name takes a place no other label holds", () => {
  const text = "Jordan Lee flew to Jordan.";
  const answers = { location: { value: ["Jordan"] }, person: { value: ["Jordan Lee"] } };
  expect(nerSpans(answers, ["location", "person"], text).prediction).toEqual([
    [0, 10, "person"],
    [19, 25, "location"],
  ]);
  // one place and two labels: both stay, so the wrong one still counts
  const twice = { company: { value: ["Lee"] }, person: { value: ["Lee"] } };
  expect(nerSpans(twice, ["company", "person"], text).prediction).toHaveLength(2);
});

test("a position that does not hold the name is not trusted", () => {
  const ask = (value: unknown, spans?: unknown) =>
    nerSpans({ person: { value, spans } }, ["person"], TEXT);
  expect(ask(["Acme"], [[0, 4]]).prediction).toEqual([[...at("Acme"), "person"]] as never);
  expect(ask(["bad name"], [[2, 12]]).error).toContain("bad name");
  expect(ask("Acme").error).toContain("not a list");
  expect(ask([7]).error).toContain("not a name");
  expect(ask(null).prediction).toEqual([]);
});
