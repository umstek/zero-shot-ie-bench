import { expect, test } from "bun:test";
import { join } from "node:path";
import { getAdapter } from "../src/providers/index.ts";
import { withMedia } from "../src/run/media.ts";
import { loadSuite } from "../src/tracks/index.ts";

const dir = join(import.meta.dir, "../../suites/decision/image-v2");

test("a media file must sit in the suite's own assets", async () => {
  const item = (await loadSuite("decision/image-v2")).items[0];
  const input = item?.input as unknown as { media: { file: string } };
  expect(
    (withMedia(item?.input as never, dir) as { media: { data: string } }).media.data,
  ).toBeTruthy();
  for (const file of ["../image-hard-v2/suite.yaml", "suite.yaml", "assets"])
    expect(() => withMedia({ ...input, media: { ...input.media, file } } as never, dir)).toThrow(
      "not a file in the suite's assets",
    );
});

test("an adapter that takes only text never sends a media item", async () => {
  let calls = 0;
  const fetchImpl = (async () => {
    calls++;
    return Response.json({});
  }) as unknown as typeof fetch;
  const input = { text: null, media: { type: "image", mime: "image/png", data: "AA==" } };
  const question = { type: "choice", options: ["East", "West"] };
  for (const id of ["openrouter.rerank", "typellm.generate"])
    expect(
      getAdapter(id).send(
        { model_id: "m", items: [{ item_id: "a", input, question }] },
        {
          baseUrl: "https://example.test",
          auth: { OPENROUTER_API_KEY: "k", TYPELLM_API_KEY: "k" },
          endpoint: "m",
          fetchImpl,
        },
      ),
    ).rejects.toThrow("cannot send media");
  expect(calls).toBe(0);
});
