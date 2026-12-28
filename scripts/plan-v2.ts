// Offline design checks only. No provider imports, request dispatch or run writes.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { parse } from "yaml";
import { type LoadedRun, loadRuns } from "../packages/lake/src/load.ts";
import { aggregateNer, parseSpans, scoreNer } from "../packages/lake/src/ner.ts";
import { loadSuite, suitesRoot } from "../packages/lake/src/suite.ts";
import type { SuiteItemOut } from "../packages/schema/src/suite.ts";

function draft<T>(id: string): T {
  return parse(readFileSync(join(suitesRoot, id, "draft.yaml"), "utf8"));
}
type Revision = {
  source: string;
  hash: string;
  keep: string[];
  diagnostic: Record<string, string | string[]>;
  drop: Record<string, string>;
};
type Row = {
  pool: string;
  id: string;
  lang: string;
  input: string;
  options: string[];
  gold: unknown;
  /** the question, where the pool has no fixed wording */
  prompt?: string;
};
type Task = "sentiment" | "topic";
type Pair = [string, Task, string, string, string, string];
type MediaItem = [string, string, string[], string, string, string?];

// Count Unicode code points in the unmarked text, including combining marks.
export function unmark(marked: string, options: string[]) {
  let input = "";
  let last = 0;
  const gold: [number, number, string][] = [];
  for (const m of marked.matchAll(/\[([^|[\]]+)\|([^|[\]]+)\]/gu)) {
    const [, label, mention] = m;
    assert(label && options.includes(label) && mention && mention.trim() === mention, marked);
    input += marked.slice(last, m.index);
    const start = Array.from(input).length;
    input += mention;
    gold.push([start, Array.from(input).length, label]);
    last = m.index + m[0].length;
  }
  input += marked.slice(last);
  assert(!/[[\]|]/.test(input), marked);
  return { input, gold };
}

function balanced(answers: unknown[], options: string[]) {
  const counts = options.map((o) => answers.filter((g) => o === g).length);
  assert(
    counts.every((n) => n > 0 && n === counts[0]) &&
      counts.reduce((a, b) => a + b, 0) === answers.length,
    `Unbalanced answers for ${options.join(", ")}: ${counts.join(", ")}`,
  );
}

export function checkDrafts() {
  const mixed = draft<
    Revision & { options: Record<Task, string[]>; add: [string, Task, string, string][] }
  >("decision/mixed-v2");
  const ner = draft<Revision & { options: string[]; add: [string, string, string][] }>(
    "ner/spans-v2",
  );
  const rows: Row[] = [];
  for (const plan of [mixed, ner]) {
    const source = loadSuite(plan.source);
    assert.equal(source.hash, plan.hash);
    const ids = [...plan.keep, ...Object.keys(plan.diagnostic), ...Object.keys(plan.drop)];
    assert.deepEqual(ids.sort(), source.items.map((i) => i.item_id).sort(), plan.source);
    for (const item of source.items) {
      const {
        item_id: id,
        lang,
        input: { text },
        question: { options },
        gold,
      } = item;
      assert(text && options);
      const alternatives = plan.diagnostic[id];
      if (Array.isArray(alternatives))
        assert(
          alternatives.includes(String(gold)) && alternatives.every((a) => options.includes(a)),
          id,
        );
      if (id in plan.drop) continue;
      const pool = plan === mixed ? "mixed" : "spans";
      rows.push({ pool: alternatives ? "diagnostic" : pool, id, lang, input: text, options, gold });
    }
  }
  for (const [id, task, gold, input] of mixed.add)
    rows.push({ pool: "mixed", id, lang: "en", input, options: mixed.options[task], gold });
  for (const [id, task, g1, a, g2, b] of draft<{ pairs: Pair[] }>("decision/contrast-v2").pairs) {
    assert.notEqual(a, b);
    for (const [suffix, input, gold] of [
      ["a", a, g1],
      ["b", b, g2],
    ] as const)
      rows.push({
        pool: "contrast",
        id: id + suffix,
        lang: "en",
        input,
        options: mixed.options[task],
        gold,
      });
  }
  const hard = draft<{
    options: { policy: string[] };
    items: [string, Task, string, string][];
    policies: { policy: string; cases: [string, string, string][] }[];
    reworded: [string, string, string][];
  }>("decision/hard-v2");
  const hardRow = (id: string, options: string[], gold: string, input: string) =>
    rows.push({ pool: "hard", id, lang: "en", input, options, gold });
  for (const [id, task, gold, input] of hard.items) hardRow(id, mixed.options[task], gold, input);
  for (const { policy, cases } of hard.policies) {
    balanced(
      cases.map(([, gold]) => gold),
      hard.options.policy,
    );
    for (const [id, gold, text] of cases)
      hardRow(id, hard.options.policy, gold, `Policy: ${policy}\nCase: ${text}`);
  }
  for (const [id, of, input] of hard.reworded) {
    const row = rows.find((r) => r.id === of);
    assert(row && row.input !== input, id);
    rows.push({ ...row, pool: "hard-reworded", id, input });
  }
  for (const pool of ["mixed", "contrast", "hard"]) {
    for (const options of Object.values(mixed.options)) {
      const answers = rows.filter((r) => r.pool === pool && options.includes(String(r.gold)));
      for (const row of answers) assert.deepEqual(row.options, options);
      balanced(
        answers.map((r) => r.gold),
        options,
      );
    }
  }
  const ml = draft<{ options: string[]; local: Record<string, Record<string, string>> }>(
    "decision/multilingual-v2",
  );
  assert.deepEqual(ml.options, mixed.options.sentiment);
  assert.deepEqual(
    Object.keys(ml.local).sort(),
    loadSuite("decision/multilingual-pool").meta.languages.sort(),
  );
  for (const [lang, examples] of Object.entries(ml.local)) {
    assert.deepEqual(Object.keys(examples).sort(), [...ml.options].sort());
    for (const [index, [gold, input]] of Object.entries(examples).entries())
      rows.push({
        pool: "local",
        id: `local-${lang}-${index}`,
        lang,
        input,
        options: ml.options,
        gold,
      });
  }
  for (const [id, , marked] of ner.add)
    rows.push({
      pool: "spans",
      id,
      lang: "en",
      options: ner.options,
      ...unmark(marked, ner.options),
    });
  type Block = { options: string[]; add: [string, string, string][] };
  for (const [pool, { options, add }] of Object.entries(
    draft<{ blocks: Record<string, Block> }>("ner/domains-v2").blocks,
  )) {
    for (const [id, lang, marked] of add)
      rows.push({ pool, id, lang, options, ...unmark(marked, options) });
  }
  type Group = { options: string[]; items: [string, string, string, string][] };
  const languages = draft<{
    which: { prompt: string; groups: Group[] };
    read: (Group & { prompt: string })[];
  }>("decision/languages-v2");
  const { prompt: which, groups } = languages.which;
  for (const { prompt, options, items } of [
    ...groups.map((g) => ({ ...g, prompt: which })),
    ...languages.read,
  ])
    for (const [id, lang, gold, input] of items)
      rows.push({ pool: "languages", id, lang, input, options, gold, prompt });
  type Fields = { fields: Record<string, string>; documents: [string, string, unknown[]][] };
  const { fields, documents } = draft<Fields>("typed-extract/fields-v2");
  for (const [id, input, gold] of documents) {
    assert.equal(gold.length, Object.keys(fields).length);
    for (const [i, kind] of Object.values(fields).entries()) {
      const v = gold[i];
      if (v === null) continue;
      if (kind === "number") assert(Number.isFinite(v), id);
      else if (kind === "date")
        assert(typeof v === "string" && new Date(v).toISOString().slice(0, 10) === v, id);
      else assert(kind === "text" && typeof v === "string", id);
    }
    rows.push({
      pool: "fields",
      id,
      lang: "en",
      input,
      options: Object.entries(fields).map(([k, v]) => `${k} ${v}`),
      gold,
    });
  }
  const ids = new Set<string>();
  const claim = (id: string) => {
    assert(id && !ids.has(id), id);
    ids.add(id);
  };
  for (const row of rows) {
    claim(row.id);
    assert(row.input.trim() && new Set(row.options).size === row.options.length);
    if (typeof row.gold === "string") assert(row.options.includes(row.gold), row.id);
  }
  const media = draft<Record<string, MediaItem[]>>("decision/media-v2");
  for (const items of Object.values(media))
    for (const [id, prompt, options, answer, file] of items) {
      claim(id);
      assert(prompt && file.startsWith(`${id}.`) && options.includes(answer), id);
      assert(options.length > 1 && new Set(options).size === options.length, id);
    }
  return { rows, media, mixed, ner };
}

// A screening inventory, never permission to transfer a prediction to a different request.
export function usable(item: SuiteItemOut, pred: unknown): boolean {
  const opts = item.question.options ?? [];
  if (item.question.type === "choice") return typeof pred === "string" && opts.includes(pred);
  return (
    item.question.type === "ner-labels" &&
    item.input.text !== null &&
    parseSpans(pred, item.input.text, new Set(opts)) !== null
  );
}

export function inventory(plan: Revision, runs: LoadedRun[]) {
  const suite = loadSuite(plan.source);
  assert.equal(plan.hash, suite.hash);
  const latest = new Map<string, LoadedRun>();
  for (const run of runs) {
    const m = run.meta;
    if (
      m.suite !== plan.source ||
      m.suite_hash !== plan.hash ||
      !["ok", "partial"].includes(m.status)
    )
      continue;
    const old = latest.get(m.deployment)?.meta;
    if (
      !old ||
      Date.parse(m.started_at) > Date.parse(old.started_at) ||
      (Date.parse(m.started_at) === Date.parse(old.started_at) && m.run_id > old.run_id)
    )
      latest.set(m.deployment, run);
  }
  return Array.from(latest.values(), ({ meta, items }) => {
    const keys = new Map(items.map((i) => [`${i.lang}/${i.item_id}`, i]));
    assert.equal(keys.size, items.length, meta.run_id);
    const candidates: string[] = [];
    const missing: string[] = [];
    const scores = [];
    const wrongContract =
      suite.meta.track === "ner" &&
      items.some(
        (i) =>
          Array.isArray(i.prediction) &&
          i.prediction.some((s) => s && typeof s === "object" && "relation" in s),
      );
    for (const item of suite.items) {
      const key = `${item.lang}/${item.item_id}`;
      const r = keys.get(key);
      const ok =
        !wrongContract &&
        r &&
        r.error === null &&
        usable(item, r.prediction) &&
        (!r.choice_options ||
          JSON.stringify(r.choice_options) === JSON.stringify(item.question.options));
      if (plan.keep.includes(item.item_id)) (ok ? candidates : missing).push(key);
      if (ok && suite.meta.track === "ner") scores.push(scoreNer(r.prediction, item.gold));
    }
    const complete = scores.length > 0 && scores.length === suite.items.length;
    return {
      suite: plan.source,
      deployment: meta.deployment,
      run_id: meta.run_id,
      source: meta.source,
      candidates,
      missing,
      wrongContract,
      v1_span_f1: complete ? aggregateNer(scores).strict.f1 : null,
      v1_document_exact: complete ? scores.filter((s) => s.correct).length / scores.length : null,
    };
  }).sort((a, b) => a.deployment.localeCompare(b.deployment));
}

export function review(rows: Row[], key: boolean) {
  return rows
    .map(({ id, lang, input, options, gold, pool, prompt }) => {
      const code = createHash("sha256")
        .update(JSON.stringify([lang, id, input, options]))
        .digest("hex")
        .slice(0, 16);
      const task = pool === "fields" ? "fields" : Array.isArray(gold) ? "ner-labels" : "choice";
      return {
        code,
        task,
        // for a question about the language, its code is the answer
        ...(id.startsWith("lg-") && !key ? {} : { lang }),
        input,
        options,
        ...(prompt && { prompt }),
        ...(key ? { id, pool, gold } : {}),
      };
    })
    .sort((a, b) => a.code.localeCompare(b.code));
}

if (import.meta.main) {
  const { rows, mixed, ner, media } = checkDrafts();
  const mode = process.argv[2];
  if (mode === "--review" || mode === "--key") {
    const [, , , flag, pool] = process.argv;
    assert(
      process.argv.length === 3 ||
        (process.argv.length === 5 && flag === "--pool" && (pool === "mixed" || pool === "spans")),
      "Optional filter: --pool mixed|spans",
    );
    const selected = pool ? rows.filter((r) => r.pool === pool) : rows;
    for (const row of review(selected, mode === "--key")) console.log(JSON.stringify(row));
  } else if (mode === "--inventory") {
    const runs = loadRuns();
    for (const plan of [mixed, ner]) {
      for (const row of inventory(plan, runs)) console.log(JSON.stringify(row));
    }
  } else {
    assert(!mode, "Use --review, --key or --inventory");
    for (const pool of new Set(rows.map((r) => r.pool)))
      console.log(pool, rows.filter((r) => r.pool === pool).length);
    for (const [pool, groups] of Object.entries(media))
      console.log(pool, groups.length, "media files");
    console.log("Drafts only. No model calls or run writes.");
  }
}
