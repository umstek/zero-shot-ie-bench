import { expect, test } from "bun:test";
import { scoreFields, sumFields } from "./fields.ts";

const gold = { id: "0042", due: null, total: 19.5 };
const answer = (id: unknown, due: unknown, total: unknown) => ({
  id: { value: id, span: [0, 4] },
  due: { value: due },
  total: { value: total },
});

test("values match exactly, and null is right only for an absent field", () => {
  expect(scoreFields(answer("0042", null, 19.5), gold)).toEqual({
    correct: 3,
    total: 3,
    present: { correct: 2, total: 2 },
    absent: { correct: 1, total: 1 },
  });
  expect(scoreFields(answer("42", "2027-01-01", null), gold).correct).toBe(0);
  expect(scoreFields(answer("0042", null, "19.5"), gold).present.correct).toBe(1);
  expect(scoreFields(answer("0042", "", 19.5), gold).absent.correct).toBe(1);
});

test("a failed request earns nothing, not even for absent fields", () => {
  for (const nothing of [null, undefined, "text", {}, { due: {} }])
    expect(scoreFields(nothing, gold).correct).toBe(0);
  const sum = sumFields([scoreFields(null, gold), scoreFields(answer("0042", null, 1), gold)]);
  expect([sum.correct, sum.total, sum.absent]).toEqual([2, 6, { correct: 1, total: 2 }]);
});
