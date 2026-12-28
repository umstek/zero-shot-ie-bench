import { expect, test } from "bun:test";
import { extractionAdapters } from "../src/providers/extract.ts";

const ask = async (at: number, input: Record<string, unknown>) => {
  let sent: Record<string, unknown> = {};
  const answers = { total_due: { value: 5 } };
  const fetchImpl = (async (_url: unknown, init?: RequestInit) => {
    sent = JSON.parse(String(init?.body));
    return Response.json({ answers, success: true, result: { answers } });
  }) as unknown as typeof fetch;
  const question = { type: "typed-extract", fields: { total_due: { type: "number" } } };
  const out = await extractionAdapters[at]?.send(
    { model_id: "m", items: [{ item_id: "a", input, question }], params: {} } as never,
    {
      baseUrl: "https://openrouter.ai",
      auth: { OPENROUTER_API_KEY: "test", CLOUDFLARE_ACCOUNT_ID: "a", CLOUDFLARE_AUTH_TOKEN: "t" },
      endpoint: "m",
      fetchImpl,
    },
  );
  return { sent, out };
};
const media = { type: "image", mime: "image/png", data: "aGk=" };

test("a picture is sent as an asset, and never dropped", async () => {
  const { sent, out } = await ask(1, { text: null, media });
  expect(sent.assets).toEqual({ page: { type: "image", format: "png", data_base64: "aGk=" } });
  expect(sent.state).toBeUndefined();
  expect(out?.results[0]?.prediction).toEqual({ total_due: { value: 5 } });
  // these would lose the picture or the text, so they stop
  for (const [at, input] of [
    [1, { text: null, media: { ...media, data: undefined } }],
    [1, { text: "also text", media }],
    [1, { text: null, media: { ...media, type: "audio" } }],
    [0, { text: null, media }],
  ] as const)
    await expect(ask(at, input)).rejects.toThrow();
});

test("a text is still sent as the state", async () => {
  const { sent } = await ask(1, { text: "Total 5" });
  expect(sent.state).toBe("Total 5");
  expect(sent.assets).toBeUndefined();
});
