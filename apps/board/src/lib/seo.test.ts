import { expect, test } from "bun:test";
import type { Deployment, RunWithTrack } from "../types";
import { pageMeta, structuredData } from "./seo";

const deployment = (model: string) =>
  ({
    deployment_id: `${model}.local`,
    model_id: `org/${model}`,
    display: model,
    org: "Org",
    kind: "local",
    status: "active",
    family: model,
  }) as unknown as Deployment;
const run = (model: string, correct: number) =>
  ({
    run_id: model,
    deployment: `${model}.local`,
    track: "decision",
    suite: "decision/video-v2",
    status: "ok",
    items: 20,
    correct,
    accuracy: correct / 20,
    errors: 0,
    p50_ms: 50,
    cost_usd: 0,
    started_at: "2026-12-05T00:00:00Z",
    where: { kind: "local", machine: "colab-l4" },
  }) as unknown as RunWithTrack;
const data = {
  deployments: ["one", "two", "untested"].map(deployment),
  runs: [run("one", 18), run("two", 15)],
};

test("a model page says how the model did, from the data", () => {
  const meta = pageMeta("/model/org/two/", data);
  expect(meta.title).toStartWith("two by Org");
  expect(meta.description).toContain("15 of 20 right on a GPU (2nd of 2), 50 ms.");
  expect(meta.modified).toBe("2026-12-05");
  expect(meta.noindex).toBeUndefined();
});

test("pages with nothing to say stay out of search engines", () => {
  expect(pageMeta("/model/org/untested", data).noindex).toBe(true);
  expect(pageMeta("/model/org/none", data).noindex).toBe(true);
  expect(pageMeta("/no-such-page", data).noindex).toBe(true);
  expect(
    structuredData("/no-such-page", pageMeta("/no-such-page", data), "https://x.test"),
  ).toEqual([]);
});

test("a job page counts models, and the start page is a dataset", () => {
  expect(pageMeta("/results/video", data).title).toContain("2 tested");
  const [dataset] = structuredData("/", pageMeta("/", data), "https://x.test");
  expect(dataset).toMatchObject({ "@type": "Dataset", url: "https://x.test/" });
});
