import { expect, test } from "bun:test";
import { loadCatalog } from "@zsib/lake";
import { getAdapter } from "../src/providers/index.ts";

test("every hosted deployment has a unique id, declared version, provider and runnable adapter", () => {
  const { models, providers } = loadCatalog();
  const ids = new Set<string>();
  for (const model of models) {
    for (const dep of model.deployments) {
      if (dep.kind !== "hosted") continue;
      expect(ids.has(dep.id), dep.id).toBe(false);
      ids.add(dep.id);
      expect(
        model.versions.some((v) => v.id === dep.version),
        dep.id,
      ).toBe(true);
      const p = providers.find((p) => p.id === dep.provider);
      expect(p?.auth?.length, dep.id).toBeGreaterThan(0);
      expect(getAdapter(dep.adapter).id).toBe(dep.adapter);
      expect(
        p?.contracts.some((c) => dep.adapter.endsWith(`.${c.name}`)),
        dep.id,
      ).toBe(true);
    }
  }
});
