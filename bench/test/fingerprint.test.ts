import { describe, expect, test } from "bun:test";
import { RunItem } from "@zsib/schema";
import {
  implementationDigest,
  isPinnedRevision,
  type RequestIdentity,
  type RequestRoute,
  requestFingerprint,
} from "../src/run/fingerprint.ts";

const route: Extract<RequestRoute, { kind: "hosted" }> = {
  kind: "hosted",
  provider: "typesafe",
  adapter: "typesafe.systemone",
  endpoint: "https://api.typesafe.ai/v1/systemone",
  base_url: "https://api.typesafe.ai/v1/systemone",
  wire_model: "jev-1.14.0",
  params: null,
};

const base: RequestIdentity = {
  deployment: "jev.typesafe",
  model_version: "jev-1.14.0",
  observed_revision: "jev-1.14.0",
  implementation: "sha256:impl",
  route,
  track: "decision",
  item_id: "i1",
  lang: "en",
  input: { text: "great", images: [] },
  question: { type: "choice", options: ["positive", "negative"] },
};

const hashOf = (patch: Partial<RequestIdentity> = {}) => requestFingerprint({ ...base, ...patch });

describe("requestFingerprint", () => {
  test("is versioned, deterministic and accepted by RunItem", () => {
    const hash = hashOf();
    expect(hash).toMatch(/^zsib-request-v1:[0-9a-f]{64}$/);
    expect(hashOf({ input: { images: [], text: "great" } })).toBe(hash);
    expect(RunItem.shape.request_fingerprint.parse(hash ?? undefined)).toBe(hash ?? undefined);
  });

  test("ignores gold, suite hash, scores, price and latency", () => {
    const extra = { gold: "negative", suite_hash: "x", score: 0, cost_usd: 9, latency_ms: 9 };
    expect(requestFingerprint({ ...base, ...extra })).toBe(hashOf());
  });

  test("changes with anything that shapes the request or its answer", () => {
    const patches: Array<Partial<RequestIdentity>> = [
      { question: { type: "choice", options: ["positive", "neutral"] } },
      { question: { type: "choice", options: ["negative", "positive"] } },
      { question: { ...base.question, instructions: "Pick one." } },
      { question: { ...base.question, criteria: { positive: "Good", negative: "Bad" } } },
      { input: { text: "awful", images: [] } },
      { item_id: "i2" },
      { lang: "cy" },
      { track: "ner" },
      { route: { ...route, params: { conversation: true } } },
      { route: { ...route, adapter: "openrouter.systemone" } },
      { route: { ...route, wire_model: "jev-1.15.0" } },
      { observed_revision: "jev-1.14.1" },
      { implementation: "sha256:other" },
    ];
    const hashes = [hashOf(), ...patches.map(hashOf)];
    expect(hashes).not.toContain(null);
    expect(new Set(hashes).size).toBe(hashes.length);
  });

  test("is omitted without verifiable evidence", () => {
    const patches: Array<Partial<RequestIdentity>> = [
      { observed_revision: null },
      { observed_revision: "typellm-latest" },
      { input: { text: "great", images: ["a.png"] } },
      { input: { text: "great", audio: "a.wav" } },
      { question: { ...base.question, context: {} } },
      { route: { ...route, adapter: "workers-ai.clef" } },
      { route: { ...route, base_url: "" } },
      { route: { ...route, endpoint: "https://api.example.org?key=redacted" } },
      { route: { ...route, params: { ...{ threshold: 0.7 }, thinking: true } } },
    ];
    for (const patch of patches) expect(hashOf(patch)).toBeNull();
  });

  test("covers the local runner route", () => {
    const local: Extract<RequestRoute, { kind: "local" }> = {
      kind: "local",
      runner: "von",
      protocol: "v1",
      machine: "seoul",
      wire_model: "von",
      runtime: { engine: "torch" },
      served_runtime: { engine: "torch" },
    };
    const hash = hashOf({ route: local });
    expect(hash).not.toBeNull();
    expect(hashOf({ route: { ...local, machine: "other" } })).not.toBe(hash);
    expect(hashOf({ route: { ...local, served_runtime: undefined } })).toBeNull();
  });
});

test("only immutable-looking revisions count as pinned", () => {
  for (const pinned of [`von-1.0@${"a".repeat(40)}`, "model-20261001", "jev-1.14.0"])
    expect(isPinnedRevision(pinned)).toBe(true);
  for (const moving of [
    "x-1.0.0-rolling",
    "d1-3b@2026-10",
    "x@unversioned",
    "lam1@step-3000",
    "baseten/elephant-1",
  ])
    expect(isPinnedRevision(moving)).toBe(false);
});

test("implementation digest is stable", () => {
  expect(implementationDigest()).toBe(implementationDigest());
});
