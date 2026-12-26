// Offline retrospective replay and gap planner for the v2 drafts or one staged
// pool. No provider imports, dispatch or writes. Historical answers are never
// verified cache hits.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { scoreDecision } from "../bench/src/tracks/decision/scorer.ts";
import { aggregateNer, scoreNer } from "../bench/src/tracks/ner/scorer.ts";
import { loadSuite } from "../bench/src/tracks/suite.ts";
import { type LoadedRun, loadRuns } from "../packages/lake/src/load.ts";
import type { SuiteItemOut } from "../packages/schema/src/suite.ts";
import { signoff } from "./freeze-v2.ts";
import { checkDrafts, inventory } from "./plan-v2.ts";

type Drafts = Pick<ReturnType<typeof checkDrafts>, "rows" | "mixed" | "ner">;
type Target = Drafts["rows"][number];
type Options = { deployment?: string; details?: boolean; staged?: string };

const PARENTS = [
  { plan: "mixed", pool: "mixed", suite: "decision/mixed-v2", type: "choice" },
  { plan: "ner", pool: "spans", suite: "ner/spans-v2", type: "ner-labels" },
] as const;

const keyOf = (lang: string, id: string) => `${lang}/${id}`;
const compare = (a: string, b: string) => (a < b ? -1 : a > b ? 1 : 0);
const only = (value: object, keys: string[]) => Object.keys(value).every((k) => keys.includes(k));

// Allowlists: any instruction, media or parameter field makes it a different request.
export function sameRequest(target: Target, source: SuiteItemOut, type: string): boolean {
  const { input, question } = source;
  return (
    only(target, ["pool", "id", "lang", "input", "options", "gold"]) &&
    only(source, ["item_id", "lang", "tier", "input", "question", "gold"]) &&
    only(input, ["text", "images"]) &&
    input.images.length === 0 &&
    only(question, ["type", "options"]) &&
    question.type === type &&
    target.id === source.item_id &&
    target.lang === source.lang &&
    target.input === input.text &&
    JSON.stringify(target.options) === JSON.stringify(question.options)
  );
}

// Regenerate the signoff from the staged votes; every staged byte must match.
function verifyStaged(drafts: Drafts, dir: string) {
  const read = (path: string) => readFileSync(join(dir, path), "utf8");
  const record = JSON.parse(read("signoff.json"));
  const parent = PARENTS.find((p) => p.suite === record?.suite);
  assert(parent && Array.isArray(record.votes), "staging: unrecognized signoff.json");
  const votes = record.votes.map((v: unknown) => JSON.stringify(v)).join("\n");
  const expected = signoff(parent.pool, drafts, votes);
  for (const [path, text] of Object.entries(expected.files))
    assert(read(path) === text, `staging: ${path} does not match today's signoff`);
  // suite_hash covers every entry of items/
  assert.deepEqual(
    readdirSync(join(dir, parent.suite, "items")),
    ["en.jsonl"],
    "staging: unexpected files in items/",
  );
  return {
    pool: parent.pool,
    hash: expected.hash,
    gold: new Map(expected.items.map((i) => [i.item_id, i.gold])),
  };
}

export function replay(drafts: Drafts, runs: LoadedRun[], options: Options = {}) {
  const staged = options.staged === undefined ? null : verifyStaged(drafts, options.staged);
  const parents = PARENTS.filter((p) => !staged || p.pool === staged.pool);
  const output = parents.flatMap((parent) => {
    const plan = drafts[parent.plan];
    const source = loadSuite(plan.source);
    const sourceItems = new Map(source.items.map((i) => [keyOf(i.lang, i.item_id), i]));
    const targets = drafts.rows
      .filter((r) => r.pool === parent.pool)
      .map((r) => (staged ? { ...r, gold: staged.gold.get(r.id) } : r))
      .sort((a, b) => compare(keyOf(a.lang, a.id), keyOf(b.lang, b.id)));
    assert.equal(new Set(targets.map((r) => r.id)).size, targets.length, "duplicate target ID");
    const retained = targets.filter((r) => plan.keep.includes(r.id));
    assert.equal(retained.length, plan.keep.length, "missing retained target");
    const digest = createHash("sha256")
      .update(
        JSON.stringify([
          parent.suite,
          parent.type,
          targets.map((r) => [r.lang, r.id, r.input, r.options, r.gold]),
        ]),
      )
      .digest("hex");

    return inventory(plan, runs)
      .filter((row) => !options.deployment || row.deployment === options.deployment)
      .map((row) => {
        const matches = runs.filter((r) => r.meta.run_id === row.run_id);
        const [run] = matches;
        assert(run && matches.length === 1, `duplicate run ID ${row.run_id}`);
        const { meta, items } = run;
        const entries = new Map(items.map((i) => [keyOf(i.lang, i.item_id), i]));
        const unknown = [...entries.keys()].filter((k) => !sourceItems.has(k)).sort(compare);
        const revisions = new Set(
          [
            meta.served_version,
            ...items.flatMap((i) => [i.served_version, i.observed_revision]),
          ].filter((v) => typeof v === "string"),
        );
        const refused =
          revisions.size > 1
            ? "mixed-revisions"
            : unknown.length
              ? "unknown-source-entry"
              : row.wrongContract
                ? "wrong-contract"
                : null;
        const candidates = new Set(row.candidates);

        const lineage = targets.map((target) => {
          const key = keyOf(target.lang, target.id);
          if (!plan.keep.includes(target.id))
            return { key, source: null, reason: "new-target-item", target };
          const item = sourceItems.get(key);
          const entry = entries.get(key);
          const reason =
            !item || !sameRequest(target, item, parent.type)
              ? "request-changed"
              : (refused ??
                (!entry
                  ? "no-source-entry"
                  : entry.error != null
                    ? "source-error"
                    : entry.prediction == null
                      ? "missing-prediction"
                      : entry.choice_options &&
                          JSON.stringify(entry.choice_options) !== JSON.stringify(target.options)
                        ? "source-options-changed"
                        : candidates.has(key)
                          ? null
                          : "invalid-prediction"));
          return { key, source: entry ?? null, reason, target };
        });

        const usable = lineage.flatMap((l) =>
          l.reason === null && l.source
            ? [{ prediction: l.source.prediction, gold: l.target.gold }]
            : [],
        );
        const complete = retained.length > 0 && usable.length === retained.length;
        let metric = null;
        if (complete && parent.type === "choice") {
          const correct = usable.filter((u) => scoreDecision(u.prediction, u.gold).correct).length;
          metric = { name: "retained_accuracy", value: correct / usable.length };
        } else if (complete) {
          const { tp, fp, fn, f1 } = aggregateNer(
            usable.map((u) => scoreNer(u.prediction, u.gold)),
          ).strict;
          // A zero corpus denominator is unscored (docs/plan/09).
          if (tp + fp + fn > 0) metric = { name: "retained_strict_span_f1", value: f1 };
        }

        return {
          deployment: row.deployment,
          parent_suite: plan.source,
          cohort: "retrospective",
          source: {
            run_id: meta.run_id,
            suite_hash: meta.suite_hash,
            origin: meta.source,
            model_version: meta.model_version,
            served_revision: meta.served_version,
            params: meta.params ?? null,
          },
          target: {
            suite: parent.suite,
            version: 2,
            status: staged ? "staged" : "draft",
            digest: `sha256:${digest}`,
            ...(staged ? { suite_hash: staged.hash } : {}),
          },
          coverage: {
            retained: retained.length,
            retained_valid: usable.length,
            source_candidates: row.candidates.length,
            complete,
          },
          budget: {
            target_items: targets.length,
            unverified_historical: usable.length,
            verified_reuse: 0,
            gap_items: targets.length - usable.length,
            full_v2_inference_items: targets.length,
          },
          additions: lineage.filter((l) => l.reason === "new-target-item").map((l) => l.key),
          gaps: lineage.flatMap((l) => (l.reason ? [{ key: l.key, reason: l.reason }] : [])),
          errors: [
            ...(refused ? [{ key: null, message: refused }] : []),
            ...unknown.map((key) => ({ key, message: "unknown-source-entry" })),
            ...lineage.flatMap((l) =>
              l.source?.error != null ? [{ key: l.key, message: l.source.error }] : [],
            ),
          ],
          metric: metric && { ...metric, items: usable.length, scope: "retained-subset-only" },
          ...(options.details
            ? {
                lineage: lineage.map(({ key, source: entry, reason, target }) => ({
                  key,
                  source: entry && { run_id: meta.run_id, key },
                  status: reason ? "gap" : "unverified-historical",
                  reason,
                  prediction: entry?.prediction ?? null,
                  [staged ? "signed_gold" : "proposed_gold"]: target.gold,
                })),
              }
            : {}),
        };
      });
  });
  assert(
    !options.deployment || output.length,
    `No compatible v1 source for deployment ${options.deployment}`,
  );
  return output.sort(
    (a, b) => compare(a.deployment, b.deployment) || compare(a.parent_suite, b.parent_suite),
  );
}

export function parseArgs(args: string[]): Options {
  const options: Options = {};
  for (let i = 0; i < args.length; i++) {
    const arg = args[i];
    if (arg === "--details" && !options.details) {
      options.details = true;
    } else if (arg === "--deployment" && options.deployment === undefined) {
      const id = args[++i];
      assert(id && !id.startsWith("--"), "--deployment needs an ID");
      options.deployment = id;
    } else if (arg === "--staged" && options.staged === undefined) {
      const dir = args[++i];
      assert(dir && !dir.startsWith("--"), "--staged needs a directory");
      options.staged = dir;
    } else {
      assert.fail(`Unknown or repeated argument: ${arg}`);
    }
  }
  return options;
}

if (import.meta.main) {
  const options = parseArgs(process.argv.slice(2));
  for (const row of replay(checkDrafts(), loadRuns(), options)) console.log(JSON.stringify(row));
}
