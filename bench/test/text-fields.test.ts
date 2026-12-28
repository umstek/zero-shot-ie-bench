import { expect, test } from "bun:test";
import { extractionAdapters, fromText } from "../src/providers/extract.ts";

const ctx = (reply: (body: Record<string, never>) => unknown, params = {}) => ({
  baseUrl: "https://openrouter.ai/api/v1",
  auth: { OPENROUTER_API_KEY: "test" },
  endpoint: "m",
  params,
  fetchImpl: (async (_: unknown, init?: RequestInit) =>
    Response.json(reply(JSON.parse(String(init?.body))))) as unknown as typeof fetch,
});

test("a text-only model is asked for text, and dates and numbers are read back", async () => {
  let sent: Record<string, unknown> = {};
  const fields = {
    due: { type: "date", instructions: "Due date" },
    total: { type: "number", decimals: 2, instructions: "Total" },
  };
  const out = await extractionAdapters[1]?.send(
    {
      model_id: "m",
      items: [{ item_id: "a", input: { text: "x" }, question: { type: "typed-extract", fields } }],
    } as never,
    ctx(
      (body) => {
        sent = body;
        return { answers: { due: { value: "5 April 2027" }, total: { value: "USD 1,240.05" } } };
      },
      { text_fields: true },
    ) as never,
  );
  expect(sent.fields).toEqual({
    due: { type: "text", instructions: "Due date" },
    total: { type: "text", instructions: "Total" },
  });
  expect(out?.results[0]?.prediction).toEqual({
    due: { value: "2027-04-05" },
    total: { value: 1240.05 },
  });
});

test("only a clear date or number is changed", () => {
  expect(fromText("date", "2027-10-01")).toBe("2027-10-01");
  expect(fromText("date", "04/05/2027")).toBe("04/05/2027");
  expect(fromText("number", "EUR 23")).toBe(23);
  expect(fromText("number", "0.00")).toBe(0);
  expect(fromText("number", "Total due USD 23")).toBe("Total due USD 23");
  expect(fromText("number", "")).toBeNull();
  expect(fromText("text", "00042")).toBe("00042");
});
