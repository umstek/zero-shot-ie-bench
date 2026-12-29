import { expect, test } from "bun:test";
import { describedQuestion } from "../bench/src/tracks/wording";
import { loadRuns } from "../packages/lake/src/load";
import { listSuites, loadSuite } from "../packages/lake/src/suite";
import { checkDrafts, inventory, review, unmark, usable } from "./plan-v2";

test("v2 keeps v1 immutable, balances core labels and separates answers from review", () => {
  const { rows, mixed, ner } = checkDrafts();
  // only the signed cores are live; the other drafts must stay undiscoverable
  const live = ["decision", "ner", "typed-extract"].flatMap((track) =>
    listSuites(track).filter((id) => id.endsWith("-v2")),
  );
  expect(live.map((id) => id.split("/").at(-1))).toEqual([
    "audio-v2",
    "contrast-v2",
    "hard-v2",
    "image-hard-v2",
    "image-v2",
    "languages-v2",
    "mixed-v2",
    "speech-languages-v2",
    "video-v2",
    "records-v2",
    "spans-v2",
    "fields-v2",
  ]);
  for (const [plan, pool] of [
    [mixed, "mixed"],
    [ner, "spans"],
  ] as const) {
    const core = rows.filter((r) => r.pool === pool);
    expect(core.length).toBe(plan.keep.length + plan.add.length);
    // a draft edit after signoff needs a new suite version
    const signed = loadSuite(plan === mixed ? "decision/mixed-v2" : "ner/spans-v2").items;
    const facts = signed.map((i) => [i.item_id, i.input.text, i.question.options, i.gold]);
    expect(facts.sort()).toEqual(core.map((r) => [r.id, r.input, r.options, r.gold]).sort());
    expect(new Set(core.map((r) => r.input)).size).toBe(core.length);
  }
  const facts = (r: { id: string; input: string; options: string[]; gold: unknown }) =>
    JSON.stringify([r.id, r.input, r.options, r.gold]);
  expect(
    loadSuite("ner/records-v2")
      .items.map((i) =>
        facts({
          id: i.item_id,
          input: i.input.text ?? "",
          options: i.question.options ?? [],
          gold: i.gold,
        }),
      )
      .sort(),
  ).toEqual(
    rows
      .filter((r) => r.pool === "shipping" || r.pool === "calendar")
      .map(facts)
      .sort(),
  );
  const languages = rows.filter((r) => r.pool === "languages");
  expect(
    loadSuite("decision/languages-v2")
      .items.map((i) => [i.item_id, i.lang, i.input.text, i.question.options, i.gold])
      .sort(),
  ).toEqual(languages.map((r) => [r.id, r.lang, r.input, r.options, r.gold]).sort());
  for (const pool of ["hard", "contrast"]) {
    const core = rows.filter((r) => r.pool === pool);
    const signed = loadSuite(`decision/${pool}-v2`).items;
    expect(signed.map((i) => [i.item_id, i.input.text, i.gold])).toEqual(
      core.map((r) => [r.id, r.input, r.gold]),
    );
    for (const i of signed)
      expect(i.question).toEqual(describedQuestion(i.question.options ?? [], pool === "hard"));
  }
  const blank = review(rows, false);
  const key = review(rows, true);
  expect(new Set(blank.map((r) => r.code)).size).toBe(rows.length);
  expect(blank.map((r) => r.code)).toEqual(key.map((r) => r.code));
  for (const r of blank) {
    const shown = [
      "code",
      "input",
      // on a question about the language, its code would be the answer
      ...("lang" in r ? ["lang"] : []),
      "options",
      ...("prompt" in r ? ["prompt"] : []),
      "task",
    ];
    expect(Object.keys(r).sort()).toEqual(shown);
    expect("lang" in r).toBe(!key.find((k) => k.code === r.code)?.id?.startsWith("lg-"));
    if (r.task === "ner-labels") expect(r.input).not.toContain("|");
  }
});

test("spans use half-open Unicode code points and retain repeated mentions", () => {
  expect(unmark("📦 [product|Tea] [product|Tea]", ["product"])).toEqual({
    input: "📦 Tea Tea",
    gold: [
      [2, 5, "product"],
      [6, 9, "product"],
    ],
  });
  expect(() => unmark("[company|Foo]", ["person"])).toThrow();
  expect(() => unmark("[person|Ada", ["person"])).toThrow();
  const item = loadSuite("ner/graded-pool").items[0];
  if (!item) throw Error("empty parent");
  expect(usable(item, [])).toBe(true);
  for (const bad of [null, [{ relation: "owns" }], [[-1, 2, "person"]], [[0, 1, "untyped"]]])
    expect(usable(item, bad)).toBe(false);
});

test("inventory checks source hashes, error status and output shape before reuse", () => {
  const { ner, mixed } = checkDrafts();
  const runs = loadRuns();
  const source = runs.find((r) => r.meta.suite === mixed.source && r.meta.status === "ok");
  if (!source) throw Error("missing mixed run");
  const mismatch = { ...source, meta: { ...source.meta, suite_hash: "other" } };
  expect(inventory(mixed, [mismatch])).toEqual([]);
  const errors = source.items.map((i) => ({ ...i, error: "failed" }));
  expect(inventory(mixed, [{ ...source, items: errors }])[0]?.candidates).toEqual([]);
  for (const row of inventory(ner, runs)) {
    if (row.wrongContract) {
      expect(row.candidates).toEqual([]);
      expect(row.v1_span_f1).toBeNull();
    }
    expect(row.candidates.length + row.missing.length).toBe(ner.keep.length);
  }
});

test("gold audit keeps ambiguous items out of the core and preserves label balance", () => {
  const { rows, mixed } = checkDrafts();
  const get = (id: string) => rows.find((r) => r.id === id);
  expect(mixed.keep).not.toContain("mp-047");
  expect(get("mp-047")?.pool).toBe("diagnostic");
  expect(get("mx-117")).toMatchObject({ pool: "mixed", gold: "sports" });
  expect(get("ns-111")).toBeUndefined();
  const alias = get("ns-116");
  if (!alias) throw Error("missing replacement");
  expect(
    (alias.gold as [number, number, string][]).map(([a, b, t]) => [
      Array.from(alias.input).slice(a, b).join(""),
      t,
    ]),
  ).toEqual([
    ["Tern", "company"],
    ["Rina Shah", "person"],
    ["Shah", "person"],
  ]);
});
