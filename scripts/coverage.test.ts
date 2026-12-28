import { expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { repoRoot } from "../packages/lake/src/suite.ts";
import { coverage } from "./coverage.ts";

test("docs/coverage.md matches the data (bun run render)", () => {
  expect(readFileSync(join(repoRoot, "docs/coverage.md"), "utf8")).toBe(coverage());
});
