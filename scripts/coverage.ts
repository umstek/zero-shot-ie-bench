// Write docs/coverage.md: what the benchmark covers along each dimension, from the
// catalog, the live suites and the stored runs. Usage: bun scripts/coverage.ts
import { writeFileSync } from "node:fs";
import { join } from "node:path";
import { loadCatalog } from "../packages/lake/src/index.ts";
import { loadRuns } from "../packages/lake/src/load.ts";
import { listSuites, loadSuite, repoRoot } from "../packages/lake/src/suite.ts";

const PLACES = [
  ["hosted", "Cloud"],
  ["colab-l4", "GPU"],
  ["seoul", "Seoul"],
] as const;
const INPUTS = [
  ["text", "Text"],
  ["image", "Pictures"],
  ["audio", "Sound"],
  ["video", "Video"],
] as const;
const JOBS: [string, string, string[]][] = [
  ["Decide", "pick one of the given answers, with a probability for each", ["decision"]],
  ["Classify", "small models that only match a text to a label", ["classify"]],
  ["Rerank", "search models, used here to rank the labels for a text", ["rerank"]],
  ["Find names", "mark people, places, codes and dates in a text", ["ner"]],
  ["Find relations", "link two names, such as a person and their employer", ["relation"]],
  ["Read fields", "fill in named fields, such as an invoice total", ["typed-extract"]],
  ["Score", "give a mark on a scale, such as 1 to 5", ["score"]],
];
const ABOUT: Record<string, string> = {
  "decision/mixed-v2": "Mood and topic of short texts",
  "decision/hard-v2": "Sarcasm, misleading topics and short policies",
  "decision/contrast-v2": "Pairs of texts that differ by a few words",
  "decision/languages-v2": "Texts in other languages: what they say, and which language it is",
  "decision/image-v2": "Easy pictures and photos",
  "decision/image-hard-v2": "Pictures that need a second step, such as reading a clock",
  "decision/audio-v2": "Sounds, music, speech, and which language is spoken",
  "decision/speech-languages-v2":
    "One clip in each of nine languages: which language, what it says",
  "decision/video-v2": "Short clips, some of which also need the sound",
  "ner/spans-v2": "People, companies, products and places",
  "ner/records-v2": "Delivery and meeting details",
  "typed-extract/fields-v2": "Invoice number, due date and total",
};

export function coverage(): string {
  const { models } = loadCatalog();
  const suites = ["decision", "ner", "typed-extract"].flatMap((track) =>
    listSuites(track)
      .filter((s) => s.endsWith("-v2"))
      .map((s) => loadSuite(`${track}/${s}`)),
  );
  const live = new Set(suites.map((s) => s.id));
  // suite -> place -> deployments with a result
  const ran = new Map<string, Set<string>>();
  for (const { meta } of loadRuns()) {
    if (!live.has(meta.suite) || !["ok", "partial"].includes(meta.status)) continue;
    const place = meta.where.kind === "local" ? meta.where.machine : "hosted";
    for (const key of [`${meta.suite}@${place}`, `any@${place}`])
      ran.set(key, (ran.get(key) ?? new Set()).add(meta.deployment));
  }
  const at = (suite: string, place: string) => ran.get(`${suite}@${place}`) ?? new Set<string>();
  const name = (display: string) => display.replace(/ \(.*\)$/, "");
  const deployments = models.flatMap((m) => m.deployments.map((d) => ({ m, d })));
  const list = (rows: typeof deployments) =>
    [...new Set(rows.map(({ d, m }) => name(String(d.display ?? m.id))))]
      .sort((a, b) => a.localeCompare(b))
      .join(", ") || "none";
  const tested = (place: string, fits: (m: (typeof models)[number]) => boolean) =>
    deployments.filter(({ m, d }) => at("any", place).has(d.id) && fits(m));
  const count = (rows: typeof deployments) => new Set(rows.map(({ m }) => m.id)).size;
  const table = (head: string[], rows: (string | number)[][]) =>
    [head, head.map(() => "---"), ...rows].map((r) => `| ${r.join(" | ")} |`).join("\n");
  const lists = (fits: (m: (typeof models)[number]) => boolean) =>
    PLACES.map(([id, title]) => `- **${title}:** ${list(tested(id, fits))}`).join("\n");
  const has = (tracks: readonly string[], m: (typeof models)[number]) =>
    m.claims.tracks.some((t) => tracks.includes(t));

  const onlyGpu = tested("colab-l4", () => true).filter(({ d }) => !at("any", "seoul").has(d.id));
  const never = deployments.filter(
    ({ m, d }) =>
      (d.status ?? m.status) === "active" && !PLACES.some(([p]) => at("any", p).has(d.id)),
  );
  const reached = new Set(PLACES.flatMap(([p]) => tested(p, () => true).map(({ m }) => m.id)));

  return `# What the benchmark covers

Made by \`bun scripts/coverage.ts\` from the catalog, the question sets and the stored results.
Do not edit it by hand. It covers version 2.

A result is one answer to five questions, the five dimensions:

1. **Input:** what does the model get? Text, a picture, sound or video.
2. **Job:** what must it do? Decide, find names, read fields and so on.
3. **Place:** where does it run? In the cloud, on a GPU, or on Seoul, a laptop without a GPU.
4. **Language:** what language is the input in?
5. **Difficulty:** easy, or needing a second step?

## 1. Input

Models with a version 2 result, by what their makers say they take. One model can be in several rows.

${table(
  ["Input", ...PLACES.map(([, t]) => t)],
  INPUTS.map(([id, title]) => [
    title,
    ...PLACES.map(([p]) => count(tested(p, (m) => m.claims.modalities.includes(id)))),
  ]),
)}

Every model takes text. These take more:

${INPUTS.slice(1)
  .map(([id, title]) => `**${title}**\n\n${lists((m) => m.claims.modalities.includes(id))}`)
  .join("\n\n")}

## 2. Job

${table(
  ["Job", "What it means", "Models in the catalog", ...PLACES.map(([, t]) => `Tested: ${t}`)],
  JOBS.map(([title, what, tracks]) => [
    title,
    what,
    models.filter((m) => has(tracks, m)).length,
    ...(title === "Score" || title === "Find relations"
      ? PLACES.map(() => "no questions")
      : PLACES.map(([p]) => count(tested(p, (m) => has(tracks, m))))),
  ]),
)}

${JOBS.filter(([t]) => t !== "Score" && t !== "Find relations")
  .map(([title, , tracks]) => `**${title}**\n\n${lists((m) => has(tracks, m))}`)
  .join("\n\n")}

## 3. Place

- **Cloud:** ${count(tested("hosted", () => true))} models.
- **GPU (NVIDIA L4):** ${count(tested("colab-l4", () => true))} models. This includes every model that ran on Seoul.
- **Seoul (laptop, no GPU):** ${count(tested("seoul", () => true))} models.
- **Tested on the GPU only:** ${list(onlyGpu)}

## 4 and 5. Language and difficulty: the questions

The last three columns count deployments with a result. The same model from two providers counts twice.

${table(
  ["Set", "What it asks", "Input", "Questions", "Languages", ...PLACES.map(([, t]) => t)],
  suites.map((s) => [
    `\`${s.id}\``,
    ABOUT[s.id] ?? "",
    INPUTS.find(([id]) => id === (s.meta.modality ?? "text"))?.[1] ?? "",
    s.items.length,
    s.meta.languages.length > 3 ? s.meta.languages.length : s.meta.languages.join(", "),
    ...PLACES.map(([p]) => at(s.id, p).size || "—"),
  ]),
)}

## What is missing

**No questions yet**

- **Scores on a scale.** ${models.filter((m) => has(["score"], m)).length} models say they can do it, and nothing tests it.
- **Relations.** ${models.filter((m) => has(["relation"], m)).length} models say they can do it, and nothing tests it.
- **Reading fields from a picture**, such as a photo of an invoice.
- **Finding names in other languages.** Only drafts exist.
- **Harder sound and harder video.** Only pictures have a harder set.
- **Long texts.** Every text is short.
- **"None of these".** No set asks whether a model can say that no answer fits.

**Questions exist, but were not asked everywhere**

- A dash in the table above is a set that never ran in that place.

**Models never tested in version 2:** ${never.length} deployments. Most are the same model from another
provider, and need a key we do not have. Models with no version 2 result from any provider:
${list(never.filter(({ m }) => !reached.has(m.id)))}.
`;
}

if (import.meta.main) writeFileSync(join(repoRoot, "docs/coverage.md"), coverage());
