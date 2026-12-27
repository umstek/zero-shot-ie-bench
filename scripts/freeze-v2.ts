// Offline human signoff and staged export. No provider imports, dispatch or run writes.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, realpathSync, statSync, writeFileSync } from "node:fs";
import { basename, dirname, join, relative, resolve, sep } from "node:path";
import { isDeepStrictEqual, parseArgs } from "node:util";
import { stringify } from "yaml";
import { loadSuite, repoRoot } from "../packages/lake/src/suite.ts";
import { SuiteItem, type SuiteItemOut, SuiteMeta } from "../packages/schema/src/suite.ts";
import { checkDrafts, review } from "./plan-v2.ts";

const pools = {
  mixed: { draft: "mixed", suite: "decision/mixed-v2" },
  spans: { draft: "ner", suite: "ner/spans-v2" },
} as const;
export type Pool = keyof typeof pools;

type Span = [number, number, string];
type Answer = string | Span[];
export type Vote = {
  code: string;
  reviewer: string; // pseudonymous lowercase token, never a name or address
  answer: Answer;
  confidence: number;
  ambiguous: boolean;
  reason: string;
  role?: "adjudicator";
};

const fields = ["answer", "ambiguous", "code", "confidence", "reason", "reviewer"];

// The answer is checked later, against the options and input of its code.
function parseVote(line: string, at: string): Vote {
  const v = JSON.parse(line);
  assert(v && typeof v === "object" && !Array.isArray(v), `${at}: not an object`);
  const expected = "role" in v ? [...fields, "role"] : fields;
  assert(isDeepStrictEqual(Object.keys(v).sort(), [...expected].sort()), `${at}: wrong fields`);
  assert(!("role" in v) || v.role === "adjudicator", `${at}: bad role`);
  assert(typeof v.code === "string", `${at}: bad code`);
  assert(
    typeof v.reviewer === "string" && /^[a-z0-9][a-z0-9_-]{0,63}$/.test(v.reviewer),
    `${at}: bad reviewer`,
  );
  assert(
    typeof v.confidence === "number" && v.confidence >= 0 && v.confidence <= 1,
    `${at}: bad confidence`,
  );
  assert(typeof v.ambiguous === "boolean", `${at}: bad ambiguous`);
  assert(typeof v.reason === "string", `${at}: bad reason`);
  return v as Vote;
}

// An exact option label, or flat half-open code-point spans in offset order.
function canonical(
  answer: unknown,
  row: { input: string; options: string[] },
  ner: boolean,
  at: string,
): Answer {
  const label = (x: unknown): x is string => typeof x === "string" && row.options.includes(x);
  if (!ner) {
    assert(label(answer), `${at}: answer is not an option label`);
    return answer;
  }
  assert(Array.isArray(answer), `${at}: answer is not a span list`);
  const length = Array.from(row.input).length;
  const spans = answer.map((span): Span => {
    assert(Array.isArray(span) && span.length === 3, `${at}: span is not a triple`);
    const [start, end, kind] = span;
    assert(
      Number.isInteger(start) && Number.isInteger(end) && start >= 0 && start < end,
      `${at}: bad span offsets`,
    );
    assert(end <= length, `${at}: span exceeds input`);
    assert(label(kind), `${at}: unknown span label`);
    return [start, end, kind];
  });
  spans.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  for (const [i, span] of spans.entries())
    assert(span[0] >= (spans[i - 1]?.[1] ?? 0), `${at}: overlapping or repeated spans`);
  return spans;
}

// Refuse live data, code and git directories, including through symlinked parents.
function stagingPath(out: string): string {
  const full = resolve(out);
  const path = join(realpathSync(dirname(full)), basename(full));
  const top = relative(realpathSync(repoRoot), path).split(sep)[0] ?? "";
  const reserved = ["suites", "runs", "catalog", "bench", "apps", "packages", "runners"];
  assert(
    !reserved.includes(top) && !path.split(sep).includes(".git"),
    `--out must be a staging directory, not ${path}`,
  );
  return path;
}

const sha256 = (text: string) => `sha256:${createHash("sha256").update(text).digest("hex")}`;

type Drafts = Pick<ReturnType<typeof checkDrafts>, "rows" | "mixed" | "ner">;

// Writes nothing: validates the votes against today's drafts and source suite,
// then returns every staged file byte for byte.
export function signoff(pool: Pool, drafts: Drafts, voteLines: string) {
  const { draft, suite: id } = pools[pool];
  const plan = drafts[draft];
  const ner = pool === "spans";
  const source = loadSuite(plan.source);
  const core = review(drafts.rows, true).filter((r) => r.pool === pool);
  const byId = new Map(core.map((r) => [r.id, r]));
  const byCode = new Map(core.map((r) => [r.code, r]));

  assert.equal(byCode.size, core.length, "duplicate review code");
  const votes = new Map<string, Vote>();
  for (const [i, line] of voteLines.split("\n").entries()) {
    if (!line.trim()) continue;
    const at = `vote line ${i + 1}`;
    const vote = parseVote(line, at);
    const row = byCode.get(vote.code);
    assert(row, `${at}: unknown code for the ${pool} core`);
    const key = `${vote.code}/${vote.reviewer}`;
    assert(!votes.has(key), `${at}: repeated reviewer vote on ${row.id}`);
    votes.set(key, { ...vote, answer: canonical(vote.answer, row, ner, at) });
  }
  const ballot = [...votes.keys()].sort().flatMap((key) => votes.get(key) ?? []);

  // Parent order for kept items, then draft order for new ones.
  const ids = [
    ...source.items.map((i) => i.item_id).filter((i) => plan.keep.includes(i)),
    ...plan.add.map((a) => a[0]),
  ];
  assert.equal(ids.length, core.length);
  const signed = ids.map((itemId) => {
    const row = byId.get(itemId);
    assert(row, `${itemId}: missing from review key`);
    const mine = ballot.filter((v) => v.code === row.code);
    const [a, b, extra] = mine.filter((v) => !v.role);
    assert(a && b && !extra, `${itemId}: need exactly two independent reviewers`);
    const [judge, second] = mine.filter((v) => v.role);
    assert(!second, `${itemId}: more than one adjudicator`);
    const proposed = canonical(row.gold, row, ner, itemId);
    const disputed =
      a.ambiguous ||
      b.ambiguous ||
      !isDeepStrictEqual(a.answer, b.answer) ||
      !isDeepStrictEqual(a.answer, proposed);
    assert(!disputed || judge, `${itemId}: unresolved, needs an adjudicator`);
    assert(disputed || !judge, `${itemId}: adjudicator without conflict or ambiguity`);
    if (judge) {
      assert(!judge.ambiguous && judge.reason.trim(), `${itemId}: undecided adjudication`);
    }
    const final = judge?.answer ?? proposed;
    const gold = isDeepStrictEqual(final, proposed) ? row.gold : final;
    const parent = source.items.find((i) => i.item_id === itemId);
    assert.equal(!!parent, plan.keep.includes(itemId), `${itemId}: cannot recycle a dropped ID`);
    const item: SuiteItemOut = SuiteItem.parse(
      parent
        ? { ...parent, gold }
        : {
            item_id: itemId,
            lang: row.lang,
            tier: null,
            input: { text: row.input, images: [] },
            question: { type: ner ? "ner-labels" : "choice", options: row.options },
            gold,
          },
    );
    assert.equal(item.lang, "en");
    const origin = parent ? "kept" : "added";
    return { item, code: row.code, origin, proposed: row.gold, adjudicated: !!judge };
  });
  const items = signed.map((s) => s.item);

  if (pool === "mixed") {
    for (const options of Object.values(drafts.mixed.options)) {
      const counts = options.map(
        (o) =>
          items.filter((i) => i.gold === o && isDeepStrictEqual(i.question.options, options))
            .length,
      );
      assert(
        counts.every((n) => n > 0 && n === counts[0]),
        `Unbalanced mixed pool for ${options.join(", ")}: ${counts.join(", ")}`,
      );
    }
  }

  const digest = sha256(
    JSON.stringify(
      ballot.map((v) => [
        v.code,
        v.reviewer,
        v.role ?? "independent",
        v.answer,
        v.confidence,
        v.ambiguous,
        v.reason,
      ]),
    ),
  );
  const meta = SuiteMeta.parse({
    id,
    version: 2,
    track: source.meta.track,
    languages: source.meta.languages,
    scorer: source.meta.scorer,
    items_license: source.meta.items_license,
    source_suite: plan.source,
    source_hash: source.hash,
    review_digest: digest,
  });

  const json = (value: unknown) => `${JSON.stringify(value, null, 2)}\n`;
  const yaml = stringify(meta);
  const lines = items.map((i) => `${JSON.stringify(i)}\n`).join("");
  const hash = sha256(yaml + lines); // the bytes and order of the bench's suite_hash
  const files = {
    [`${id}/suite.yaml`]: yaml,
    [`${id}/items/en.jsonl`]: lines,
    "source-map.json": json({
      suite: id,
      source: { suite: plan.source, hash: source.hash },
      items: signed.map(({ item, code, origin }) => ({ item_id: item.item_id, code, origin })),
    }),
    // Written last: a staging directory without it is incomplete.
    "signoff.json": json({
      suite: id,
      suite_hash: hash,
      review_digest: digest,
      items: signed.map(({ item, code, proposed, adjudicated }) => ({
        item_id: item.item_id,
        code,
        proposed_gold: proposed,
        gold: item.gold,
        adjudicated,
      })),
      votes: ballot,
    }),
  };
  return { id, hash, review_digest: digest, items, files };
}

export function freeze(pool: string, votesPath: string, outPath: string) {
  assert(pool === "mixed" || pool === "spans", "--pool must be mixed or spans");
  assert(votesPath.endsWith(".jsonl") && statSync(votesPath).isFile(), "--votes must be a .jsonl");
  const out = stagingPath(outPath);
  const signed = signoff(pool, checkDrafts(), readFileSync(votesPath, "utf8"));
  const { id, hash, review_digest, items, files } = signed;

  const put = ([path, text]: [string, string]) =>
    writeFileSync(join(out, path), text, { flag: "wx" });
  mkdirSync(out); // not recursive: fails on any existing path
  mkdirSync(join(out, id, "items"), { recursive: true });
  const entries = Object.entries(files);
  entries.slice(0, -1).forEach(put);
  const staged = loadSuite(id, { root: out });
  assert.equal(staged.meta.version, 2);
  assert.equal(staged.hash, hash);
  assert.deepEqual(staged.items, items);
  entries.slice(-1).forEach(put);
  return { id, hash, review_digest };
}

if (import.meta.main) {
  const { values } = parseArgs({
    options: { pool: { type: "string" }, votes: { type: "string" }, out: { type: "string" } },
  });
  assert(
    values.pool && values.votes && values.out,
    "Usage: bun scripts/freeze-v2.ts --pool mixed|spans --votes <file.jsonl> --out <new dir>",
  );
  console.log(JSON.stringify(freeze(values.pool, values.votes, values.out)));
}
