import { expect, test } from "bun:test";
import type { RunAggregate } from "@zsib/lake";
import { costTable } from "../src/render/formatters.ts";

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
