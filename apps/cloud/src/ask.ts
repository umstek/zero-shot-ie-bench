// Client-side hosted ask: the same adapter call the old playground's server
// made (and the bench CLI makes), but in the browser with the USER'S OWN key
// instead of server env vars. Keys live in React state only — they ride the
// adapter call straight to the provider and are never stored, logged, or put
// in a URL. The page is static, so there is no server to receive anything.

import {
  type AdapterContext,
  AdapterError,
  endpointIsUrl,
  getAdapter,
} from "@zsib/bench/providers";
import type { TrackRequestOut, TrackResponseOut } from "@zsib/schema";
import { acceptsChoice, deploymentStatus } from "@zsib/schema/availability";
import type { HostedDeployment, ProviderRow } from "./types";

export type AskOutcome = {
  deployment: string;
  adapter: string;
  model: string;
  prediction: unknown;
  prob: number | null;
  error: string | null;
  latencyMs: number;
  computeMs: number | null;
};

export class AskError extends Error {
  /** fetch TypeError — most likely the provider sent no CORS headers. */
  corsSuspected: boolean;
  constructor(message: string, opts: { corsSuspected?: boolean } = {}) {
    super(message);
    this.name = "AskError";
    this.corsSuspected = opts.corsSuspected ?? false;
  }
}

export type HostedQuestion =
  | { type: "choice"; options: string[] }
  | { type: "typed-extract"; fields: Record<string, { type: "text" | "number" | "date" }> };

export function makeQuestion(extract: boolean, text: string): HostedQuestion {
  const rows = text
    .split("\n")
    .map((s) => s.trim())
    .filter(Boolean);
  if (!extract) {
    if (rows.length < 2) throw new AskError("Enter at least two options, one per line.");
    if (new Set(rows).size !== rows.length) throw new AskError("Enter each option only once.");
    return { type: "choice", options: rows };
  }
  if (!rows.length) throw new AskError("Enter a field name and type, e.g. invoice_number text.");
  const fields: Record<string, { type: "text" | "number" | "date" }> = Object.create(null);
  for (const row of rows) {
    const [key, kind, ...rest] = row.split(/\s+/);
    if (
      !key ||
      !/^[A-Za-z][A-Za-z0-9_-]*$/.test(key) ||
      rest.length ||
      (kind !== "text" && kind !== "number" && kind !== "date")
    )
      throw new AskError("Each line needs a field name followed by text, number or date.");
    if (Object.hasOwn(fields, key)) throw new AskError("Enter each field only once.");
    fields[key] = { type: kind };
  }
  return { type: "typed-extract", fields };
}

export function canTry(d: HostedDeployment, p?: ProviderRow): boolean {
  return (
    d.kind === "hosted" &&
    !!p &&
    !p.cli_only &&
    deploymentStatus(d) === "active" &&
    (acceptsChoice(d.claims) ||
      (d.adapter === "openrouter.extractions" && d.claims.tracks.includes("typed-extract")))
  );
}

export async function askHosted(args: {
  deployment: HostedDeployment;
  providers: Array<ProviderRow>;
  /** user keys keyed by the provider's env var NAMES (from provider.auth) */
  keys: Record<string, string>;
  state: string;
  question: HostedQuestion;
}): Promise<AskOutcome> {
  const { deployment, providers, keys, state, question } = args;
  const provider = providers.find((p) => p.id === deployment.provider);
  if (!provider) throw new AskError(`unknown provider "${deployment.provider}"`);

  if (
    !canTry(deployment, provider) ||
    (question.type === "typed-extract") !== (deployment.adapter === "openrouter.extractions")
  )
    throw new AskError("This deployment is unavailable for this browser request.");
  if (provider.browser?.ok === false)
    throw new AskError("Browser calls blocked. Use the benchmark CLI.");
  const missing = (provider.auth ?? []).filter((name) => !(keys[name] ?? "").trim());
  if (missing.length > 0) throw new AskError(`missing key(s): ${missing.join(", ")}`);

  // same AdapterContext the bench CLI builds server-side — except auth comes
  // from the form, keyed by the catalog provider's env var names
  const ctx: AdapterContext = {
    baseUrl: provider.base_url ?? "",
    auth: Object.fromEntries(
      (provider.auth ?? []).map((name) => [name, (keys[name] ?? "").trim()]),
    ),
    endpoint: deployment.endpoint,
    params: deployment.params,
    // same rule as bench/src/cli.ts: a URL endpoint selects by the pinned
    // api_slug, a slug endpoint IS the wire model
    model: endpointIsUrl(deployment.endpoint) ? (deployment.api_slug ?? undefined) : undefined,
  };
  const adapter = getAdapter(deployment.adapter);
  const req: TrackRequestOut = {
    model_id: deployment.endpoint,
    items: [{ item_id: "cloud", input: { text: state }, question }],
  };

  let response: TrackResponseOut;
  let latencyMs: number;
  try {
    const t0 = performance.now();
    response = await adapter.send(req, ctx);
    latencyMs = Math.round(performance.now() - t0);
  } catch (err) {
    if (err instanceof AdapterError) throw new AskError(err.message);
    // fetch() network failure surfaces as TypeError — in a browser that is
    // almost always a CORS block (or the provider being unreachable)
    if (err instanceof TypeError) {
      throw new AskError(err.message, { corsSuspected: true });
    }
    throw new AskError(err instanceof Error ? err.message : String(err));
  }

  const result = response.results.find((r) => r.item_id === "cloud");
  return {
    deployment: deployment.deployment_id,
    adapter: deployment.adapter,
    model: ctx.model ?? ctx.endpoint,
    prediction: result?.prediction ?? null,
    prob: result?.prob ?? null,
    error: result?.error ?? null,
    latencyMs,
    computeMs: response.compute_ms || null,
  };
}
