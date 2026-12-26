import { expect, test } from "bun:test";
import type { RunAggregate } from "@zsib/lake";
import { costTable, multilingualTable } from "../src/render/formatters.ts";

test("zero spend requires an explicit free route, preferring the run's endpoint", () => {
  const table = (endpoint: string, cost_usd = 0) =>
    costTable(
      [
        {
          deployment: "id",
          suite: "decision/mixed-pool",
          status: "ok",
          items: 10,
          where: { kind: "hosted", endpoint },
          cost_usd,
        } as RunAggregate,
      ],
      [{ deployment_id: "id", model_id: "model", kind: "hosted", endpoint: "now:free" }],
    );
  expect(table("native")).toContain("| id | n/a | n/a | n/a |");
  expect(table("model:free")).toContain("| id | $0 | n/a | $0 (free tier) |");
  expect(table("paid", 0.002)).toContain("| id | $0.002 | n/a | $0.0002 |");
});

test("partial results report item errors alongside score and spend", () => {
  const runs = [
    {
      deployment: "id",
      suite: "decision/multilingual-pool",
      status: "partial",
      items: 10,
      errors: 8,
      accuracy: 0.2,
      per_language: [{ lang: "cy", items: 10, correct: 2, accuracy: 0.2 }],
      cost_usd: 1,
      where: { kind: "hosted" },
    } as RunAggregate,
  ];
  const deps = [{ deployment_id: "id", model_id: "model", kind: "hosted" }];
  expect(multilingualTable(runs, deps, {})).toContain("id (partial, 8/10 errors)");
  expect(costTable(runs, deps)).toContain("$1 (partial, 8/10 errors)");
});
