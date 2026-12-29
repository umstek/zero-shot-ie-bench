import { expect, test } from "bun:test";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { inputState } from "../src/providers/wire";
import { loadSuite } from "../src/tracks/suite";

const item = (media: unknown) => ({
  item_id: "a",
  input: { text: null, images: [], media },
  question: {},
});

test("media goes out in the part its type needs, and never without its bytes", () => {
  const state = (type: string, mime: string) =>
    inputState(item({ type, mime, file: "assets/secret-name", data: "QUJD" }) as never);
  expect(state("image", "image/png")).toEqual([
    { type: "image_url", image_url: { url: "data:image/png;base64,QUJD" } },
  ]);
  // audio takes the bare base64
  expect(state("audio", "audio/wav")).toEqual([
    { type: "input_audio", input_audio: { data: "QUJD", format: "wav" } },
  ]);
  expect(state("video", "video/mp4")).toEqual([
    { type: "video_url", video_url: { url: "data:video/mp4;base64,QUJD" } },
  ]);
  expect(() => inputState(item({ type: "image", mime: "image/png" }) as never)).toThrow("bytes");
  expect(inputState({ item_id: "t", input: { text: "hi" }, question: {} } as never)).toBe("hi");
});

test("every media file is the reviewed one, and its name gives nothing away", async () => {
  for (const name of ["image", "image-hard", "audio", "video"]) {
    const modality = name.split("-")[0] as string;
    const suite = await loadSuite(`decision/${name}-v2`);
    expect(suite.meta.modality).toBe(modality as "image");
    for (const i of suite.items) {
      const media = i.input.media as { type: string; file: string; sha256: string };
      const bytes = readFileSync(join(suite.dir, media.file));
      expect(createHash("sha256").update(bytes).digest("hex")).toBe(media.sha256);
      expect(media.type).toBe(modality);
      expect(media.file).toMatch(/^assets\/[0-9a-f]{16}\.(png|jpg|wav|mp4)$/);
      expect(i.question.options).toContain(i.gold as string);
    }
  }
});
