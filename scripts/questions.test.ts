import { expect, test } from "bun:test";
import type { LoadedRun } from "../packages/lake/src/load.ts";
import { pickRuns, questions } from "./questions.ts";

const run = (id: string, status: string, started: string, machine?: string) =>
  ({
    meta: {
      run_id: id,
      deployment: "d",
      status,
      started_at: started,
      where: machine ? { kind: "local", machine } : { kind: "hosted" },
    },
    items: [{}],
  }) as unknown as LoadedRun;

test("one run is shown per system: complete, then GPU, then newest", () => {
  const pick = (...runs: LoadedRun[]) => pickRuns(runs, 1).map((r) => r.meta.run_id);
  expect(pick(run("old", "ok", "1"), run("new", "ok", "2"))).toEqual(["new"]);
  expect(pick(run("ok", "ok", "1"), run("partial", "partial", "2"))).toEqual(["ok"]);
  expect(pick(run("gpu", "ok", "1", "colab-l4"), run("cpu", "ok", "2", "seoul"))).toEqual(["gpu"]);
  expect(pickRuns([run("short", "ok", "1")], 2)).toEqual([]);
});

test("every question has an answer that can be given, and none leaves out its wording", () => {
  for (const set of questions([]))
    for (const q of set.items) {
      expect(Boolean(q.text || q.media)).toBe(true);
      if (q.type === "choice") {
        expect(q.ask).toBeTruthy();
        expect(q.options).toContain(q.gold as string);
        expect((q.options ?? []).length).toBeLessThan(11); // one digit per answer
      }
    }
});
