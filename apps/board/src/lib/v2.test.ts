import { expect, test } from "bun:test";
import type { Deployment, RunWithTrack } from "../types";
import { v2Rows } from "./v2";

test("an unfinished run never replaces a complete one", () => {
  const run = (deployment: string, started_at: string, items: number, status = "ok") =>
    ({
      deployment,
      started_at,
      items,
      status,
      correct: items,
      accuracy: 1,
      suite: "decision/mixed-v2",
      where: { kind: "hosted" },
    }) as unknown as RunWithTrack;
  const deployments = ["a", "b", "c"].map(
    (deployment_id) => ({ deployment_id, display: deployment_id }) as Deployment,
  );
  const rows = v2Rows(
    deployments,
    [
      run("a", "2026-12-01", 48),
      run("a", "2026-12-02", 1, "partial"),
      run("b", "2026-12-01", 48),
      run("b", "2026-12-02", 48, "partial"),
      run("c", "2026-12-02", 40, "partial"),
    ],
    "hosted",
  );
  expect(rows.map((r) => [r.key, r.main?.started_at])).toEqual([
    ["hosted/a", "2026-12-01"],
    ["hosted/b", "2026-12-01"],
  ]);
});
