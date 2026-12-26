import { expect, test } from "bun:test";
import { acceptsChoice, deploymentStatus } from "./availability.ts";

test("sunsets apply at the UTC day boundary even to earlier static builds", () => {
  const route = { status: "active", expires_on: "2026-12-28" };
  expect(deploymentStatus(route, "2026-12-27")).toBe("active");
  expect(deploymentStatus(route, "2026-12-28")).toBe("retired");
  expect(deploymentStatus({ status: "unavailable" })).toBe("unavailable");
  expect(acceptsChoice(["ner", "typed-extract"])).toBe(false);
  expect(acceptsChoice(["classify", "ner"])).toBe(true);
  expect(acceptsChoice(["rerank"])).toBe(true);
});
