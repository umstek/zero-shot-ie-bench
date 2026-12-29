import { expect, test } from "bun:test";
import { checkedVotes } from "./languages-suite.ts";

test("a language question needs two reviewers who agree with its answer", () => {
  const rows = [{ code: "c", id: "lg-1", gold: "Danish" }];
  const vote = (reviewer: string, more = {}) => ({
    code: "c",
    reviewer,
    blind: true,
    answer: "Danish",
    confidence: 1,
    ambiguous: false,
    ...more,
  });
  const check =
    (...votes: ReturnType<typeof vote>[]) =>
    () =>
      checkedVotes(rows, votes);
  expect(check(vote("ai-1"), vote("ai-2"))()).toHaveLength(1);
  expect(check(vote("ai-1"))).toThrow("two reviewers");
  expect(check(vote("ai-1"), vote("ai-1"))).toThrow("two reviewers");
  expect(check(vote("ai-1"), vote("ai-2", { answer: "Swedish" }))).toThrow("Swedish");
  expect(check(vote("ai-1"), vote("ai-2", { ambiguous: true }))).toThrow("ai-2");
  // an unnatural text stays only if a person approved it
  const odd = vote("ai-2", { natural: false });
  expect(check(vote("ai-1"), odd)).toThrow("ai-2");
  expect(check(vote("human-1"), odd)()).toHaveLength(1);
});
