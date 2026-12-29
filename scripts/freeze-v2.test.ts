// All votes here are synthetic test fixtures, never review evidence.
import { afterAll, expect, test } from "bun:test";
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { loadSuite, repoRoot } from "../packages/lake/src/suite";
import { freeze, type Pool, type Vote } from "./freeze-v2";
import { checkDrafts, review } from "./plan-v2";

const tmp = mkdtempSync(join(tmpdir(), "freeze-v2-"));
afterAll(() => rmSync(tmp, { recursive: true, force: true }));

const drafts = checkDrafts();
const key = review(drafts.rows, true);
let serial = 0;

function row(id: string) {
  const found = key.find((r) => r.id === id);
  if (!found) throw Error(`no row ${id}`);
  return found;
}

function vote(id: string, reviewer: string, extra: Partial<Vote> = {}): Vote {
  const { code, gold } = row(id);
  const answer = gold as Vote["answer"];
  return { code, reviewer, answer, confidence: 1, ambiguous: false, reason: "test", ...extra };
}

function votes(pool: Pool): Vote[] {
  return key
    .filter((r) => r.pool === pool)
    .flatMap((r) => ["test-a", "test-b"].map((who) => vote(String(r.id), who)));
}

// Replace every vote on one item with three that agree on a new answer.
function adjudicate(all: Vote[], id: string, answer: Vote["answer"]): Vote[] {
  return [
    ...all.filter((v) => v.code !== row(id).code),
    vote(id, "test-a", { answer }),
    vote(id, "test-b", { answer }),
    vote(id, "test-c", { answer, role: "adjudicator" }),
  ];
}

function run(pool: Pool, all: object[], out = join(tmp, `out-${++serial}`)) {
  const file = join(tmp, `votes-${++serial}.jsonl`);
  writeFileSync(file, all.map((v) => `${JSON.stringify(v)}\n`).join(""));
  return { out, file, result: () => freeze(pool, file, out) };
}

for (const [pool, id, plan] of [
  ["mixed", "decision/mixed-v2", drafts.mixed],
  ["spans", "ner/spans-v2", drafts.ner],
] as const) {
  test(`${pool} round trips deterministically without overwriting`, () => {
    const first = run(pool, votes(pool));
    const { hash } = first.result();
    const suite = loadSuite(id, { root: first.out });
    expect(suite.hash).toBe(hash);
    expect(suite.meta.version).toBe(2);
    expect(suite.items.length).toBe(plan.keep.length + plan.add.length);
    const source = loadSuite(plan.source);
    for (const item of source.items.filter((i) => plan.keep.includes(i.item_id))) {
      const staged = suite.items.find((i) => i.item_id === item.item_id);
      expect(JSON.stringify(staged)).toBe(JSON.stringify(item));
    }
    for (const item of suite.items) {
      expect(item.input.text).toBe(row(item.item_id).input);
      expect(item.question.options).toEqual(row(item.item_id).options);
    }
    for (const file of ["suite.yaml", "items/en.jsonl"])
      expect(readFileSync(join(suite.dir, file), "utf8")).not.toContain("test-a");
    expect(existsSync(join(first.out, "source-map.json"))).toBe(true);
    expect(existsSync(join(first.out, "signoff.json"))).toBe(true);
    expect(first.result).toThrow(/EEXIST/);
    expect(run(pool, votes(pool).reverse()).result().hash).toBe(hash);
  });
}

test("the hard pool carries its full rules and needs no source suite", () => {
  const hard = run("hard", votes("hard"));
  const { hash } = hard.result();
  const suite = loadSuite("decision/hard-v2", { root: hard.out });
  expect(suite.hash).toBe(hash);
  expect(suite.items.length).toBe(drafts.rows.filter((r) => r.pool === "hard").length);
  expect(suite.items.every((i) => i.question.instructions && i.question.criteria)).toBe(true);
  expect("source_suite" in suite.meta).toBe(false);
  expect(() => run("hard", votes("hard").slice(1)).result()).toThrow(/two independent/);
});

test("the fields pool stores typed gold by name with its instructions", () => {
  const fields = run("fields", votes("fields"));
  const { hash } = fields.result();
  const suite = loadSuite("typed-extract/fields-v2", { root: fields.out });
  expect(suite.hash).toBe(hash);
  for (const item of suite.items) {
    expect(Object.values(item.gold as object)).toEqual(row(item.item_id).gold as unknown[]);
    expect(Object.keys(item.question.fields as object)).toEqual(Object.keys(item.gold as object));
  }
  const [first, ...rest] = votes("fields");
  if (!first) throw Error("no votes");
  expect(() => run("fields", [{ ...first, answer: [1, null, "x"] }, ...rest]).result()).toThrow(
    /value per field/,
  );
});

test("adjudication changes gold while keeping the request", () => {
  const swapped = adjudicate(
    adjudicate(votes("mixed"), "mp-001", "negative"),
    "mp-003",
    "positive",
  );
  const mixed = run("mixed", swapped);
  mixed.result();
  const [item] = loadSuite("decision/mixed-v2", { root: mixed.out }).items;
  const [parent] = loadSuite(drafts.mixed.source).items;
  expect(item).toEqual({ ...parent, gold: "negative" } as typeof item);

  const spans = run("spans", adjudicate(votes("spans"), "np-001", []));
  spans.result();
  expect(loadSuite("ner/spans-v2", { root: spans.out }).items[0]?.gold).toEqual([]);
});

test("unresolved, unknown, repeated and malformed votes leave no output", () => {
  const all = votes("mixed");
  const first = vote("mp-001", "test-a");
  const others = all.filter((v) => v.code !== first.code || v.reviewer !== first.reviewer);
  const judge = vote("mp-001", "test-c", { role: "adjudicator" });
  const withFirst = (extra: object) => [{ ...first, ...extra }, ...others];
  const cases: [object[], RegExp][] = [
    [[], /two independent/],
    [all.slice(1), /two independent/],
    [[...all, vote("mp-001", "test-c")], /two independent/],
    [[...all, first], /repeated reviewer/],
    [[...all, { ...judge, reviewer: "test-a" }], /repeated reviewer/],
    [[...all, { ...first, code: "0000000000000000" }], /unknown code/],
    [[...all, vote("np-001", "test-a")], /unknown code/],
    [withFirst({ answer: "negative" }), /unresolved/],
    [withFirst({ ambiguous: true }), /unresolved/],
    [[...withFirst({ ambiguous: true }), { ...judge, ambiguous: true }], /undecided/],
    [[...all, judge], /without conflict/],
    [withFirst({ answer: "Positive" }), /not an option/],
    [withFirst({ confidence: 1.1 }), /bad confidence/],
    [withFirst({ reviewer: "Test-A" }), /bad reviewer/],
    [withFirst({ note: "extra" }), /wrong fields/],
    [adjudicate(all, "mp-001", "negative"), /Unbalanced/],
  ];
  for (const [bad, message] of cases) {
    const attempt = run("mixed", bad);
    expect(attempt.result).toThrow(message);
    expect(existsSync(attempt.out)).toBe(false);
  }
});

test("span answers must be flat, known and within code-point bounds", () => {
  const all = votes("spans");
  const length = Array.from(row("ns-109").input).length;
  for (const [answer, message] of [
    [[[0, length + 1, "product"]], /exceeds input/],
    [[[1, 1, "product"]], /offsets/],
    [[[0, 1, "animal"]], /unknown span label/],
    [
      [
        [0, 3, "product"],
        [2, 4, "company"],
      ],
      /overlapping/,
    ],
    [
      [
        [0, 1, "product"],
        [0, 1, "product"],
      ],
      /repeated/,
    ],
    ["product", /span list/],
  ] as const) {
    const bad = [...all, { ...vote("ns-109", "test-c"), answer }];
    expect(run("spans", bad).result).toThrow(message);
  }
});

test("live and existing paths are refused", () => {
  const { file } = run("mixed", votes("mixed"));
  for (const dir of ["suites", "runs", "catalog", ".git"])
    expect(() => freeze("mixed", file, join(repoRoot, dir, "freeze-test"))).toThrow(/staging/);
  expect(() => freeze("mixed", file, tmp)).toThrow(/EEXIST/);
});
