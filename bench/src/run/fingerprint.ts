// Per-item request identity: a versioned SHA-256 over an explicit allowlist of
// what determines a response. Gold, suite hash, scores, price and latency are
// never read. Anything that cannot be verified yields no fingerprint.
import { createHash } from "node:crypto";
import { readdirSync, readFileSync } from "node:fs";
import { join, relative } from "node:path";
import type { HostedParams } from "../providers/types.ts";

const FORMAT = "zsib-request-v1";

// Adapters whose URL or wire model comes from account configuration
// (ctx.auth), which is not part of the identity.
const ACCOUNT_ROUTED = new Set([
  "bailian.systemone",
  "foundry.systemone",
  "snowflake.decide",
  "workers-ai.clef",
]);
const ACCOUNT_ROUTED_PROVIDERS = new Set([
  "bailian",
  "cloudflare-workers-ai",
  "foundry",
  "snowflake",
]);

export type RequestRoute =
  | {
      kind: "hosted";
      provider: string;
      adapter: string;
      endpoint: string;
      base_url: string;
      wire_model: string;
      params: HostedParams | null;
    }
  | {
      kind: "local";
      runner: string;
      protocol: string;
      machine: string;
      wire_model: string;
      runtime: Record<string, unknown>;
      served_runtime: unknown;
    };

export type RequestIdentity = {
  deployment: string;
  model_version: string;
  observed_revision: string | null;
  implementation: string;
  route: RequestRoute;
  track: string;
  item_id: string;
  lang: string;
  input: Record<string, unknown>;
  question: Record<string, unknown>;
};

/** Positive evidence only: a commit/content digest, a full date or an x.y.z
 *  version. With "name@tag", the tag alone has to qualify. */
export function isPinnedRevision(revision: string): boolean {
  if (/(^|[^a-z])(latest|unversioned|main|master|head|preview|stable)([^a-z]|$)/i.test(revision))
    return false;
  const tag = revision.slice(revision.lastIndexOf("@") + 1);
  return (
    /(^|[^0-9a-f])([0-9a-f]{40}|[0-9a-f]{64})$/i.test(tag) ||
    /(^|\D)20\d{2}(-?)(0[1-9]|1[0-2])\2(0[1-9]|[12]\d|3[01])$/.test(tag) ||
    /(^|[^\d.])v?\d+\.\d+\.\d+$/.test(tag)
  );
}

/** Digest of the request-preparing bench sources (paths and contents). */
export function implementationDigest(srcDir = join(import.meta.dir, "..")): string {
  const providers = join(srcDir, "providers");
  const files = [
    join(srcDir, "cli.ts"),
    join(srcDir, "local", "runner-client.ts"),
    join(srcDir, "run", "fingerprint.ts"),
    ...readdirSync(providers, { recursive: true, encoding: "utf8" })
      .filter((name) => name.endsWith(".ts"))
      .map((name) => join(providers, name)),
  ].sort();
  const hash = createHash("sha256");
  for (const file of files) {
    const body = readFileSync(file);
    hash.update(`${relative(srcDir, file)}\0${body.length}\0`);
    hash.update(body);
  }
  return `sha256:${hash.digest("hex")}`;
}

/** JSON with sorted object keys; array order is significant. */
function canonical(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(canonical).join(",")}]`;
  if (typeof value === "object" && value !== null) {
    const entries = Object.entries(value)
      .filter(([, v]) => v !== undefined)
      .sort(([a], [b]) => (a < b ? -1 : 1))
      .map(([k, v]) => `${JSON.stringify(k)}:${canonical(v)}`);
    return `{${entries.join(",")}}`;
  }
  return JSON.stringify(value) ?? "null";
}

function onlyKeys(value: object, allowed: readonly string[]): boolean {
  return Object.keys(value).every((key) => allowed.includes(key));
}

function runtimeOf(value: unknown): Record<string, unknown> | null {
  const keys = ["engine", "dtype", "quant", "device", "batch"];
  if (typeof value !== "object" || value === null || !onlyKeys(value, keys)) return null;
  return value as Record<string, unknown>;
}

/** A URL carrying credentials or a query may hold secrets or routing state. */
function plainUrl(value: string): boolean {
  if (!URL.canParse(value)) return false;
  const url = new URL(value);
  return !url.username && !url.password && !url.search && !url.hash;
}

export function requestFingerprint(id: RequestIdentity): string | null {
  const { route, input, question } = id;
  if (!id.observed_revision || !isPinnedRevision(id.observed_revision)) return null;
  if (!id.deployment || !id.model_version || !id.implementation || !route.wire_model) return null;
  // media is referenced by path, so its content is unverified
  if (!onlyKeys(input, ["text", "images"]) || typeof input.text !== "string") return null;
  if (input.images !== undefined && !(Array.isArray(input.images) && input.images.length === 0))
    return null;
  if (!onlyKeys(question, ["type", "options", "instructions", "criteria"])) return null;

  let target: Record<string, unknown>;
  if (route.kind === "hosted") {
    if (ACCOUNT_ROUTED.has(route.adapter) || ACCOUNT_ROUTED_PROVIDERS.has(route.provider))
      return null;
    if (
      !plainUrl(route.base_url) ||
      (route.endpoint.startsWith("http") && !plainUrl(route.endpoint))
    )
      return null;
    const p = route.params;
    if (
      p &&
      !onlyKeys(p, [
        "label_descriptions",
        "choice_as_noul",
        "conversation",
        "thinking",
        "thinking_budget",
      ])
    )
      return null;
    target = {
      kind: route.kind,
      provider: route.provider,
      adapter: route.adapter,
      endpoint: route.endpoint,
      base_url: route.base_url,
      wire_model: route.wire_model,
      params: {
        label_descriptions: p?.label_descriptions,
        choice_as_noul: p?.choice_as_noul,
        conversation: p?.conversation,
        thinking: p?.thinking,
        thinking_budget: p?.thinking_budget,
      },
    };
  } else {
    const runtime = runtimeOf(route.runtime);
    const served = runtimeOf(route.served_runtime);
    if (!runtime || !served || !route.machine) return null;
    target = {
      kind: route.kind,
      runner: route.runner,
      protocol: route.protocol,
      machine: route.machine,
      wire_model: route.wire_model,
      runtime,
      served_runtime: served,
    };
  }

  const payload = canonical({
    format: FORMAT,
    deployment: id.deployment,
    model_version: id.model_version,
    observed_revision: id.observed_revision,
    implementation: id.implementation,
    route: target,
    track: id.track,
    batch: 1,
    item_id: id.item_id,
    lang: id.lang,
    input: { text: input.text, images: [] },
    question: {
      type: question.type,
      options: question.options,
      instructions: question.instructions,
      criteria: question.criteria,
    },
  });
  return `${FORMAT}:${createHash("sha256").update(payload).digest("hex")}`;
}
