import { expect, test } from "bun:test";
import { latestMixedPoolRun } from "./lib/latest";
import { buildPicks } from "./picks";
import type { Deployment, RunWithTrack } from "./types";

test("picks skip unavailable and expired deployments while history retains partial results", () => {
  const deployments = [
    { deployment_id: "active", status: "active" },
    { deployment_id: "missing", status: "unavailable" },
    { deployment_id: "ended", status: "active", expires_on: "2000-01-01" },
  ] as Deployment[];
  const runs = deployments.map(({ deployment_id }) => ({
    deployment: deployment_id,
    suite: "decision/mixed-pool",
    track: "decision",
    started_at: "2026-01-01",
    status: "partial",
    accuracy: 0.95,
    errors: 1,
    items: 20,
    cost_usd: 1,
  })) as RunWithTrack[];
  expect(latestMixedPoolRun(runs).size).toBe(deployments.length);
  const picks = buildPicks(deployments, runs).flatMap((p) => p.rows);
  expect(picks.length).toBeGreaterThan(0);
  expect(picks.every((r) => r.deployment.deployment_id === "active")).toBe(true);
});
