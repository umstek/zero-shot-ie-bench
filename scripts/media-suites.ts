// Build the picture, sound and video suites from the draft, the made files and a person's votes.
// Usage: bun scripts/media-suites.ts --files <dir made by media-v2.py> --votes <votes.jsonl>
// Never touches a suite that exists: a changed question needs a new version.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { copyFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { extname, join } from "node:path";
import { parseArgs } from "node:util";
import { stringify } from "yaml";
import { repoRoot } from "../packages/lake/src/suite.ts";
import { SuiteItem, SuiteMeta } from "../packages/schema/src/suite.ts";
import { checkDrafts } from "./plan-v2.ts";

const SUITES = {
  image: ["image", "photo"],
  audio: ["sound", "music", "speech"],
  video: ["video", "audiovisual"],
  "image-hard": ["picture-hard"],
} as const;
const MIME: Record<string, string> = {
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".wav": "audio/wav",
  ".mp4": "video/mp4",
};

// Votes that differ from the planned answer, and what the file itself shows.
const CHECKED: Record<string, string> = {
  "sl-01": "A speech-to-text model heard Spanish and wrote out the planned sentence.",
  "sl-02": "A speech-to-text model heard Portuguese and wrote out the planned sentence.",
  "sl-03": "A speech-to-text model heard Italian and wrote out the planned sentence.",
  "sl-05": "A speech-to-text model heard Dutch and wrote out the planned sentence, bar one word.",
  "hi-08b": "Turning the blue shape in code gives A. B and C match only its mirror image.",
  "vi-04b": "By frame count, blue is on screen for 72 of 96 frames.",
};

/** The voting page's code for a question: its wording, options and the file's bytes. */
export function mediaCode(id: string, prompt: string, options: string[], bytes: Uint8Array) {
  const list = options.map((o) => JSON.stringify(o)).join(", ");
  const facts = `["${id}", ${JSON.stringify(prompt)}, [${list}]]`;
  return createHash("sha256").update(facts).update(bytes).digest("hex").slice(0, 16);
}

if (import.meta.main) {
  const { values } = parseArgs({
    options: { files: { type: "string" }, votes: { type: "string" } },
  });
  assert(values.files && values.votes, "need --files and --votes");
  const votes = new Map(
    readFileSync(values.votes, "utf8")
      .split("\n")
      .filter(Boolean)
      .map((l) => JSON.parse(l))
      .map((v) => [v.code, v]),
  );
  const { media } = checkDrafts();
  assert.deepEqual(Object.keys(media).sort(), Object.values(SUITES).flat().sort());
  for (const [name, kinds] of Object.entries(SUITES)) {
    const modality = name.split("-")[0];
    const id = `decision/${name}-v2`;
    const dir = join(repoRoot, "suites", id);
    if (existsSync(dir)) {
      console.log(id, "exists, left alone");
      continue;
    }
    const files: [string, string][] = [];
    const reviews: unknown[] = [];
    const items = kinds.flatMap((kind) =>
      (media[kind] ?? []).map(([item_id, prompt, options, gold, made]) => {
        const from = join(values.files as string, made);
        const bytes = readFileSync(from);
        const code = mediaCode(item_id, prompt, options, bytes);
        const vote = votes.get(code);
        assert(vote, `${item_id}: nobody voted on this file`);
        const checked = CHECKED[item_id];
        assert.equal(vote.answer !== gold, !!checked, `${item_id}: vote ${vote.answer}`);
        const ext = extname(made);
        // the name says nothing about the answer
        const file = `assets/${code}${ext}`;
        files.push([from, file]);
        reviews.push({ item_id, gold, vote: vote.answer, confidence: vote.confidence, checked });
        return SuiteItem.parse({
          item_id,
          lang: "en",
          tier: null,
          kind,
          input: {
            text: null,
            images: [],
            media: {
              type: modality,
              file,
              mime: MIME[ext],
              sha256: createHash("sha256").update(bytes).digest("hex"),
            },
          },
          question: { type: "choice", options, instructions: prompt },
          gold,
        });
      }),
    );
    const meta = SuiteMeta.parse({
      id,
      version: 2,
      track: "decision",
      languages: ["en"],
      scorer: "exact-choice",
      items_license: null,
      modality,
      reviewers: "one person, see review.json",
    });
    mkdirSync(join(dir, "items"), { recursive: true });
    mkdirSync(join(dir, "assets"));
    for (const [from, file] of files) copyFileSync(from, join(dir, file));
    writeFileSync(join(dir, "suite.yaml"), stringify(meta));
    writeFileSync(join(dir, "items/en.jsonl"), items.map((i) => `${JSON.stringify(i)}\n`).join(""));
    writeFileSync(join(dir, "review.json"), `${JSON.stringify(reviews, null, 2)}\n`);
    console.log(id, items.length);
  }
}
