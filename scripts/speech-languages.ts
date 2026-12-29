// Make decision/speech-languages-v2: one spoken clip per language, asked two ways.
// Usage: bun scripts/speech-languages.ts <clip dir> [--suite]
// Without --suite it makes missing clips and writes down what a speech-to-text model hears.
// With --suite it builds the suite from checked.json. Never touches a suite that exists.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { copyFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { stringify } from "yaml";
import { loadCatalog } from "../packages/lake/src/index.ts";
import { repoRoot } from "../packages/lake/src/suite.ts";
import { SuiteItem, SuiteMeta } from "../packages/schema/src/suite.ts";
import { checkDrafts } from "./plan-v2.ts";

const dir = process.argv[2] ?? "";
assert(dir, "Usage: <clip dir> [--suite]");
const VOICE = "google/gemini-3.8-flash-lite-tts";
const LISTENER = "elevenlabs/scribe-v3";
const names = new Map(loadCatalog().languages.map((l) => [l.code, l.name]));
// the shop texts of languages-v2, already checked
const rows = checkDrafts().rows.filter((r) => r.pool === "languages" && /^rd-0\d$/.test(r.id));
const languages = rows.map((r) => names.get(r.lang) as string).sort();
const checkedPath = join(dir, "checked.json");
type Checked = Record<string, { heard: string; ok: boolean; note?: string }>;
const checked: Checked = existsSync(checkedPath)
  ? JSON.parse(readFileSync(checkedPath, "utf8"))
  : {};

async function post(path: string, body: object) {
  const r = await fetch(`https://openrouter.ai/api/v1${path}`, {
    method: "POST",
    headers: {
      authorization: `Bearer ${process.env.OPENROUTER_API_KEY}`,
      "content-type": "application/json",
    },
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(50_000),
  });
  if (!r.ok) throw new Error(`${r.status} ${(await r.text()).slice(0, 300)}`);
  return r;
}

async function makeClip(file: string, input: string) {
  const r = await post("/audio/speech", {
    model: VOICE,
    input,
    voice: "Kore",
    response_format: "pcm",
  });
  const args = ["-f", "s16le", "-ar", "24000", "-ac", "1", "-i", "-", "-ar", "16000", "-ac", "1"];
  const clean = ["-map_metadata", "-1", "-fflags", "+bitexact", file];
  const p = Bun.spawn(["ffmpeg", "-y", "-loglevel", "error", ...args, ...clean], {
    stdin: new Uint8Array(await r.arrayBuffer()),
  });
  assert.equal(await p.exited, 0, file);
}

if (!process.argv.includes("--suite")) {
  await Promise.all(
    rows
      .map(async (r) => {
        const file = join(dir, `${r.lang}.wav`);
        if (!existsSync(file)) await makeClip(file, r.input);
        if (!checked[r.lang]) {
          const data = readFileSync(file).toString("base64");
          const reply = await post("/audio/transcriptions", {
            model: LISTENER,
            input_audio: { data, format: "wav" },
          });
          const { text } = (await reply.json()) as { text: string };
          checked[r.lang] = { heard: text, ok: false };
        }
        console.log(`${r.lang}\n  said:  ${r.input}\n  heard: ${checked[r.lang]?.heard}`);
      })
      .map((p) => p.catch((e) => console.log(String(e)))),
  );
  writeFileSync(checkedPath, `${JSON.stringify(checked, null, 2)}\n`);
} else {
  const id = "decision/speech-languages-v2";
  const suite = join(repoRoot, "suites", id);
  assert(!existsSync(suite), `${id} exists, left alone`);
  const review: unknown[] = [];
  const items = rows.flatMap((r) => {
    const check = checked[r.lang];
    assert(check?.ok, `${r.lang}: clip not checked`);
    const bytes = readFileSync(join(dir, `${r.lang}.wav`));
    const sha256 = createHash("sha256").update(bytes).digest("hex");
    review.push({ lang: r.lang, said: r.input, made_with: VOICE, listener: LISTENER, ...check });
    // the name says nothing about the answer
    const media = {
      type: "audio",
      file: `assets/${sha256.slice(0, 16)}.wav`,
      mime: "audio/wav",
      sha256,
    };
    const ask = (kind: string, instructions: string, options: string[], gold: string) =>
      SuiteItem.parse({
        item_id: `${kind}-${r.lang}`,
        lang: r.lang,
        tier: null,
        kind,
        input: { text: null, images: [], media },
        question: { type: "choice", options, instructions },
        gold,
      });
    return [
      ask("which", "Which language is this person speaking?", languages, names.get(r.lang) ?? ""),
      ask("understand", r.prompt ?? "", r.options, String(r.gold)),
    ];
  });
  const codes = rows.map((r) => r.lang).sort();
  const meta = SuiteMeta.parse({
    id,
    version: 2,
    track: "decision",
    languages: codes,
    scorer: "exact-choice",
    items_license: null,
    modality: "audio",
    reviewers: "texts by two AI models, clips by a speech-to-text model, see review.json",
  });
  mkdirSync(join(suite, "items"), { recursive: true });
  mkdirSync(join(suite, "assets"));
  for (const { lang } of rows) {
    const from = join(dir, `${lang}.wav`);
    const sha256 = createHash("sha256").update(readFileSync(from)).digest("hex");
    copyFileSync(from, join(suite, `assets/${sha256.slice(0, 16)}.wav`));
  }
  writeFileSync(join(suite, "suite.yaml"), stringify(meta));
  for (const lang of codes)
    writeFileSync(
      join(suite, `items/${lang}.jsonl`),
      items
        .filter((i) => i.lang === lang)
        .map((i) => `${JSON.stringify(i)}\n`)
        .join(""),
    );
  writeFileSync(join(suite, "review.json"), `${JSON.stringify(review, null, 2)}\n`);
  console.log(id, items.length);
}
