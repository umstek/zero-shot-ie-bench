import { expect, test } from "bun:test";
import { acceptsChoice, deploymentStatus } from "./availability.ts";

test("sunsets apply at the UTC day boundary even to earlier static builds", () => {
  const route = { status: "active", expires_on: "2026-12-28" };
  expect(deploymentStatus(route, "2026-12-27")).toBe("active");
  expect(deploymentStatus(route, "2026-12-28")).toBe("retired");
  expect(deploymentStatus({ status: "unavailable" })).toBe("unavailable");
});

test("only open-label classifiers, decisions and rerankers accept arbitrary options", () => {
  expect(acceptsChoice({ tracks: ["decision"], capabilities: { custom_labels: false } })).toBe(
    false,
  );
  expect(acceptsChoice({ tracks: ["ner", "typed-extract"] })).toBe(false);
  expect(acceptsChoice({ tracks: ["classify", "ner"] })).toBe(true);
  expect(acceptsChoice({ tracks: ["rerank"] })).toBe(true);
});
