import { expect, test } from "bun:test";
import type { Question, QuestionSet } from "../types";
import { isRight, ranking, toSpan } from "./quiz";

const question = (over: Partial<Question>): Question => ({
  id: "q1",
  lang: "en",
  type: "choice",
  text: "",
  ask: null,
  options: ["a", "b"],
  criteria: null,
  fields: null,
  gold: "a",
  ...over,
});

test("names and fields are right only when all of them are", () => {
  const names = question({
    type: "ner-labels",
    gold: [
      [0, 3, "person"],
      [5, 8, "place"],
    ],
  });
  const both: [number, number, string][] = [
    [5, 8, "place"],
    [0, 3, "person"],
  ];
  expect(isRight(names, both)).toBe(true);
  expect(isRight(names, both.slice(1))).toBe(false);
  const fields = question({ type: "typed-extract", gold: { id: "007", total: 19.5, due: null } });
  expect(isRight(fields, { id: "007", total: 19.5, due: null })).toBe(true);
  expect(isRight(fields, { id: "7", total: 19.5, due: null })).toBe(false);
  expect(isRight(question({}), null)).toBe(false);
});

test("spans count characters, not JavaScript units, and drop outer spaces", () => {
  expect(toSpan("😀 Ana  left", 2, 7, "person")).toEqual([2, 5, "person"]);
  expect(toSpan("a  b", 1, 3, "person")).toBeNull();
});

test("a visitor is placed among systems asked the same questions", () => {
  const set = (id: string, systems: QuestionSet["systems"]): QuestionSet => ({
    id,
    title: id,
    input: "text",
    reviewers: null,
    items: [question({ id: "q1" }), question({ id: "q2", gold: "b" })],
    systems,
  });
  const sets = [
    set("one", [
      { deployment: "best", answers: "01" },
      { deployment: "half", answers: "0-" },
      { deployment: "worst", answers: "10" },
    ]),
    set("two", [{ deployment: "best", answers: "01" }]),
  ];
  const { total, places } = ranking(sets, { "one/q1": "a", "one/q2": "a" });
  expect(total).toBe(2);
  expect(places.map((p) => [p.deployment, p.right, p.rank])).toEqual([
    ["best", 2, 1],
    [null, 1, 2],
    ["half", 1, 2],
    ["worst", 0, 4],
  ]);
  // only "best" was asked both sets, and a skipped question does not count
  const both = ranking(sets, { "one/q1": "a", "one/q2": null, "two/q1": "a" });
  expect(both.total).toBe(2);
  expect(both.places.map((p) => p.deployment)).toEqual([null, "best"]);
});
