import { expect, test } from "bun:test";
import { askHosted, canTry, makeQuestion } from "./ask";
import type { HostedDeployment, ProviderRow } from "./types";

const route: HostedDeployment = {
  kind: "hosted",
  provider: "test",
  deployment_id: "model.test",
  model_id: "model",
  family: "model",
  org: "test",
  version: "1",
  status: "active",
  zdr_safe: null,
  endpoint: "model",
  adapter: "openrouter.decisions",
  claims: { tracks: ["decision"] },
};
const provider: ProviderRow = {
  id: "test",
  name: "test",
  auth: ["KEY"],
  base_url: "https://api.test",
};

test("browser picker excludes unavailable, CLI-only and incompatible deployments", () => {
  expect(canTry(route, provider)).toBe(true);
  expect(canTry({ ...route, status: "unavailable" }, provider)).toBe(false);
  expect(canTry({ ...route, expires_on: "2020-01-01" }, provider)).toBe(false);
  expect(canTry(route, { ...provider, cli_only: true })).toBe(false);
  expect(canTry({ ...route, claims: { tracks: ["ner"] } }, provider)).toBe(false);
  expect(
    canTry(
      { ...route, adapter: "openrouter.extractions", claims: { tracks: ["typed-extract"] } },
      provider,
    ),
  ).toBe(true);
});
test("blocked CORS routes never send credentials", async () => {
  await expect(
    askHosted({
      deployment: route,
      providers: [{ ...provider, browser: { ok: false, note: "blocked" } }],
      state: "text",
      keys: { KEY: "dummy" },
      question: makeQuestion(false, "yes\nno"),
    }),
  ).rejects.toThrow("Browser calls blocked");
});
test("the field editor accepts named types and rejects duplicates or malformed rows", () => {
  expect(makeQuestion(true, "id text\nprice number\nordered date")).toEqual({
    type: "typed-extract",
    fields: { id: { type: "text" }, price: { type: "number" }, ordered: { type: "date" } },
  });
  for (const bad of ["", "a text\na number", "a bogus", "abc date time", "__proto__ number"])
    expect(() => makeQuestion(true, bad)).toThrow();
  expect(() => makeQuestion(false, "no\n no")).toThrow();
});
