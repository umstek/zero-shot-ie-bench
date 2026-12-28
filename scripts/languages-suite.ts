// Build decision/languages-v2 from its draft and the checks of its answers.
// Usage: bun scripts/languages-suite.ts --votes <votes.jsonl> [--votes <more.jsonl>]
// Never touches a suite that exists: a changed question needs a new version.
import assert from "node:assert/strict";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { parseArgs } from "node:util";
import { stringify } from "yaml";
import { repoRoot } from "../packages/lake/src/suite.ts";
import { SuiteItem, SuiteMeta } from "../packages/schema/src/suite.ts";
import { checkDrafts, review } from "./plan-v2.ts";

type Vote = {
  code: string;
  reviewer: string;
  /** false for a reviewer who had already seen the planned answer */
  blind: boolean;
  answer: string;
  confidence: number;
  ambiguous: boolean;
  natural?: boolean;
  reason?: string;
};

/** Votes per question. Two reviewers must agree with the planned answer, and
 *  nobody may differ or find a second right answer. A text called unnatural
 *  stays only if a person approved it. */
export function checkedVotes(rows: { code: string; id?: string; gold?: unknown }[], votes: Vote[]) {
  return rows.map(({ code, id, gold }) => {
    const mine = votes.filter((v) => v.code === code);
    const names = new Set(mine.map((v) => v.reviewer));
    assert(names.size === mine.length && names.size >= 2, `${id}: needs two reviewers`);
    const person = mine.some((v) => v.reviewer.startsWith("human"));
    for (const v of mine)
      assert(
        v.answer === gold && !v.ambiguous && (v.natural !== false || person),
        `${id}: ${v.reviewer} answered ${v.answer}. ${v.reason ?? ""}`,
      );
    return {
      item_id: id,
      gold,
      votes: mine.map(({ reviewer, blind, answer, confidence, natural, reason }) => ({
        reviewer,
        blind,
        answer,
        confidence,
        ...(natural === false ? { natural, reason } : {}),
      })),
    };
  });
}

if (import.meta.main) {
  const { values } = parseArgs({ options: { votes: { type: "string", multiple: true } } });
  assert(values.votes?.length, "need --votes");
  const id = "decision/languages-v2";
  const dir = join(repoRoot, "suites", id);
  assert(!existsSync(join(dir, "suite.yaml")), `${id} exists, left alone`);
  const votes: Vote[] = values.votes.flatMap((path) =>
    readFileSync(path, "utf8")
      .split("\n")
      .filter(Boolean)
      .map((l) => JSON.parse(l)),
  );
  const rows = checkDrafts().rows.filter((r) => r.pool === "languages");
  const reviews = checkedVotes(review(rows, true), votes);
  const items = rows.map((r) =>
    SuiteItem.parse({
      item_id: r.id,
      lang: r.lang,
      tier: null,
      input: { text: r.input, images: [] },
      question: { type: "choice", options: r.options, instructions: r.prompt },
      gold: r.gold,
    }),
  );
  const languages = [...new Set(items.map((i) => i.lang))].sort();
  const people = reviews.filter((r) => r.votes.some((v) => v.reviewer.startsWith("human"))).length;
  const meta = SuiteMeta.parse({
    id,
    version: 2,
    track: "decision",
    languages,
    scorer: "exact-choice",
    items_license: null,
    reviewers: `two AI models, and a person for ${people} of ${items.length}, see review.json`,
  });
  mkdirSync(join(dir, "items"), { recursive: true });
  writeFileSync(join(dir, "suite.yaml"), stringify(meta));
  for (const lang of languages)
    writeFileSync(
      join(dir, `items/${lang}.jsonl`),
      items
        .filter((i) => i.lang === lang)
        .map((i) => `${JSON.stringify(i)}\n`)
        .join(""),
    );
  reviews.sort((a, b) => String(a.item_id).localeCompare(String(b.item_id)));
  writeFileSync(join(dir, "review.json"), `${JSON.stringify(reviews, null, 2)}\n`);
  console.log(id, items.length);
}
