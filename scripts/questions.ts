// Write build/questions.json and build/media/: every scored version 2 question, its answer,
// and what each tested system answered. The board's questions page reads it.
import { copyFileSync, mkdirSync, writeFileSync } from "node:fs";
import { basename, join } from "node:path";
import { askedQuestion } from "../bench/src/tracks/wording.ts";
import { UNSCORED_PAIRS } from "../packages/lake/src/aggregate.ts";
import { type LoadedRun, loadRuns } from "../packages/lake/src/load.ts";
import { listSuites, loadSuite, repoRoot } from "../packages/lake/src/suite.ts";
import type { SuiteItemOut } from "../packages/schema/src/suite.ts";

const TITLES: [string, string][] = [
  ["decision/mixed-v2", "Mood and topic"],
  ["decision/hard-v2", "Harder texts and policies"],
  ["decision/contrast-v2", "Almost the same texts"],
  ["decision/languages-v2", "Other languages, written"],
  ["ner/spans-v2", "Find the names"],
  ["ner/records-v2", "Find delivery and meeting details"],
  ["typed-extract/fields-v2", "Read an invoice"],
  ["decision/image-v2", "Easy pictures"],
  ["decision/image-hard-v2", "Harder pictures"],
  ["decision/audio-v2", "Sounds, music and speech"],
  ["decision/speech-languages-v2", "Other languages, spoken"],
  ["decision/video-v2", "Video"],
];

// the schema lets these two through without a type
type Media = { type: "image" | "audio" | "video"; file: string } | undefined;
const mediaOf = (item: SuiteItemOut) => item.input.media as Media;

/** One run per deployment: complete, finished before partial, GPU before laptop, then newest. */
export function pickRuns(runs: LoadedRun[], size: number) {
  const rank = ({ meta }: LoadedRun) =>
    [
      meta.status === "ok" ? 1 : 0,
      meta.where.kind === "local" && meta.where.machine === "colab-l4" ? 1 : 0,
      meta.started_at,
    ].join("/");
  const best = new Map<string, LoadedRun>();
  for (const run of runs) {
    if (!["ok", "partial"].includes(run.meta.status) || run.items.length < size) continue;
    const old = best.get(run.meta.deployment);
    if (!old || rank(run) > rank(old)) best.set(run.meta.deployment, run);
  }
  return [...best.values()].sort((a, b) => a.meta.deployment.localeCompare(b.meta.deployment));
}

export function questions(runs: LoadedRun[]) {
  const live = ["decision", "ner", "typed-extract"].flatMap((track) =>
    listSuites(track)
      .filter((s) => s.endsWith("-v2"))
      .map((s) => `${track}/${s}`),
  );
  const untitled = live.filter((id) => !TITLES.some(([t]) => t === id));
  if (untitled.length) throw new Error(`give these sets a title: ${untitled.join(", ")}`);
  return TITLES.map(([id, title]) => {
    const suite = loadSuite(id);
    // naming the language of a written text is stored but not shown on the board
    const items = suite.items.filter(
      (i) => !UNSCORED_PAIRS.has(i.item_id.slice(0, -1)) && !i.item_id.startsWith("lg-"),
    );
    return {
      id,
      title,
      input: suite.meta.modality ?? "text",
      reviewers:
        (suite.meta.reviewers as string | undefined)?.replace(", see review.json", "") ?? null,
      items: items.map((i) => {
        const q = askedQuestion(id, i.question);
        const media = mediaOf(i);
        // for a question about the language, its code is the answer
        const aboutLanguage = i.item_id.startsWith("which-");
        return {
          id: i.item_id,
          lang: aboutLanguage ? null : i.lang,
          type: q.type,
          text: i.input.text,
          media: media && { type: media.type, url: `/data/media/${basename(media.file)}` },
          ask: q.instructions ?? null,
          options: q.options ?? null,
          criteria: q.criteria ?? null,
          fields: q.fields ?? null,
          gold: i.gold,
        };
      }),
      // one character per question: the option picked, or 1 and 0 for right and wrong
      systems: pickRuns(
        runs.filter((r) => r.meta.suite === id),
        suite.items.length,
      ).map(({ meta, items: rows }) => {
        const byId = new Map(rows.map((r) => [r.item_id, r]));
        return {
          deployment: meta.deployment,
          answers: items
            .map((i) => {
              const row = byId.get(i.item_id);
              if (i.question.type !== "choice") return row?.correct ? "1" : "0";
              const at = row?.error ? -1 : (i.question.options ?? []).indexOf(`${row?.prediction}`);
              return at < 0 ? "-" : String(at);
            })
            .join(""),
        };
      }),
    };
  });
}

if (import.meta.main) {
  const media = join(repoRoot, "build/media");
  mkdirSync(media, { recursive: true });
  const all = questions(loadRuns());
  for (const { id } of all) {
    const suite = loadSuite(id);
    for (const item of suite.items) {
      const file = mediaOf(item)?.file;
      if (file) copyFileSync(join(suite.dir, file), join(media, basename(file)));
    }
  }
  writeFileSync(join(repoRoot, "build/questions.json"), JSON.stringify(all));
  console.log(`questions: ${all.reduce((n, s) => n + s.items.length, 0)} in ${all.length} sets`);
}
