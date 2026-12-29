// bench CLI — run | canary | doctor (docs/plan/05 phase 4).
// `bun src/cli.ts <command>` (or `bun run dev`).

import { loadCatalog } from "@zsib/lake";
import type { RunItemOut, TrackResponseOut } from "@zsib/schema";
import { acceptsChoice, deploymentStatus } from "@zsib/schema/availability";
import {
  fetchInfo,
  matchMachine,
  type RunnerInfoOut,
  RunnerUnavailableError,
  sendTrack,
} from "./local/runner-client.ts";
import type { AdapterContext } from "./providers/index.ts";
import { AdapterError, getAdapter } from "./providers/index.ts";
import {
  implementationDigest,
  type RequestIdentity,
  requestFingerprint,
} from "./run/fingerprint.ts";
import { withMedia } from "./run/media.ts";
import { type RunIdentity, RunWriter } from "./run/writer.ts";
import { getScorer } from "./tracks/index.ts";
import { loadSuite } from "./tracks/suite.ts";
import { askedQuestion } from "./tracks/wording.ts";

const ENV_URL_PREFIX = "ZSIB_RUNNER_"; // ZSIB_RUNNER_GLINER=http://127.0.0.1:8000

type Totals = {
  items: number;
  correct: number | null;
  cost_usd: number;
  p50_ms: number | null;
  p95_ms: number | null;
  errors: number;
};

/** normalize a provider usage block into run-item fields; cost keys vary
 *  (openrouter: {cost}, others report tokens only) — tokens always ride */
function usageOf(usage: unknown): {
  cost_usd: number;
  tokens: { in: number | null; out: number | null } | null;
} {
  if (typeof usage !== "object" || usage === null) {
    return { cost_usd: 0, tokens: null };
  }
  const u = usage as Record<string, unknown>;
  const cost =
    typeof u.cost === "number"
      ? u.cost
      : typeof u.cost_usd === "number"
        ? (u.cost_usd as number)
        : 0;
  const input = u.input_tokens ?? u.prompt_tokens;
  const output = u.output_tokens ?? u.completion_tokens;
  const tokens =
    typeof input === "number" || typeof output === "number"
      ? {
          in: typeof input === "number" ? input : null,
          out: typeof output === "number" ? output : null,
        }
      : null;
  return { cost_usd: cost, tokens };
}

/** status from the item rows: all-error = failed, some-error = partial */
function statusOf(items: ReadonlyArray<{ error: string | null }>): "ok" | "partial" | "failed" {
  const errors = items.filter((i) => typeof i.error === "string").length;
  if (errors === 0) return "ok";
  if (errors >= items.length) return "failed";
  return "partial";
}

function totalsOf(
  items: ReadonlyArray<{
    correct: boolean | null;
    latency_ms: number | null;
    cost_usd: number;
    error: string | null;
  }>,
): Totals {
  const scored = items.filter((i) => typeof i.correct === "boolean");
  const latencies = items
    .map((i) => i.latency_ms)
    .filter((v): v is number => typeof v === "number")
    .sort((a, b) => a - b);
  const pct = (p: number) =>
    latencies.length === 0
      ? null
      : (latencies[Math.min(Math.ceil((p / 100) * latencies.length), latencies.length) - 1] ??
        null);
  return {
    items: items.length,
    correct: scored.length > 0 ? scored.filter((i) => i.correct === true).length : null,
    cost_usd: items.reduce((s, i) => s + i.cost_usd, 0),
    p50_ms: pct(50),
    p95_ms: pct(95),
    errors: items.filter((i) => typeof i.error === "string").length,
  };
}

/** the option → probability vector an adapter attached to a result row
 *  (TrackResponse rows are loose; the systemone adapters add `probs` when the
 *  wire labels the distribution) */
function probsOf(
  result: TrackResponseOut["results"][number] | undefined,
): NonNullable<RunItemOut["probs"]> | null {
  const p = (result as { probs?: unknown } | undefined)?.probs;
  return typeof p === "object" && p !== null ? (p as Record<string, number>) : null;
}

/** optional run-item identity fields; empty for errors and unknown revisions */
function identityOf(
  error: string | null,
  id: RequestIdentity,
): Pick<RunItemOut, "observed_revision" | "request_fingerprint"> {
  if (error !== null || !id.observed_revision) return {};
  const fingerprint = requestFingerprint(id);
  return {
    observed_revision: id.observed_revision,
    ...(fingerprint ? { request_fingerprint: fingerprint } : {}),
  };
}

/** The name every hosted question is sent under. Suite IDs are numbered in order, so
 *  they could hint at the answer. */
const ASKED = "question";

async function runDeployment(
  deploymentId: string,
  suiteId: string,
  opts: { root?: string },
): Promise<void> {
  const catalog = loadCatalog();
  const model = catalog.models.find((m) => m.deployments.some((d) => d.id === deploymentId));
  const deployment = model?.deployments.find((d) => d.id === deploymentId);
  if (!model || !deployment) throw new Error(`unknown deployment "${deploymentId}"`);
  const suite = await loadSuite(suiteId);
  const scorer = getScorer(suite.meta.track);
  const identity: RunIdentity = {
    deployment: deployment.id,
    model_version: deployment.version,
    suite: suite.meta.id,
    suite_version: suite.meta.version,
    suite_hash: suite.hash,
    params: {},
  };
  const implementation = implementationDigest();
  const { modality } = suite.meta;
  if (modality && !model.claims.modalities.includes(modality))
    throw new Error(`${model.id} does not take ${modality} input`);
  // other islands would ignore the file and guess
  if (modality && deployment.kind === "local" && deployment.runner !== "small-decisions")
    throw new Error(`the ${deployment.runner} runner does not take ${modality} files`);
  // read and check every file before the first request
  const inputs = new Map(suite.items.map((i) => [i.item_id, withMedia(i.input, suite.dir)]));

  if (deployment.kind === "hosted") {
    const status = deploymentStatus({ ...deployment, status: deployment.status ?? model.status });
    if (status !== "active") throw new Error(`${deploymentId} is ${status}`);
    if (
      !(suite.meta.track === "decision"
        ? acceptsChoice(model.claims)
        : model.claims.tracks.includes(suite.meta.track))
    )
      throw new Error(`${deploymentId} does not support ${suite.meta.track}`);
    const provider = catalog.providers.find((p) => p.id === deployment.provider);
    if (!provider) throw new Error(`unknown provider ${deployment.provider}`);
    const auth: Record<string, string> = {};
    for (const name of provider.auth ?? []) {
      const value = process.env[name]?.trim();
      if (!value) throw new Error(`Missing ${name} for ${provider.name}`);
      auth[name] = value;
    }
    identity.params = deployment.params ?? {};
    const ctx: AdapterContext = {
      baseUrl: provider.base_url ?? "",
      auth,
      params: deployment.params,
      endpoint: deployment.endpoint,
      // the pinned api_slug is the wire model only where the endpoint is a
      // URL (typesafe); slug endpoints ARE the wire model (a :free variant
      // api_slug would clobber it — elephant-1 taught us this)
      model: deployment.endpoint.startsWith("http")
        ? (model.versions.find((v) => v.id === deployment.version)?.api_slug ?? undefined)
        : undefined,
    };
    const adapter = getAdapter(deployment.adapter);
    // the bench owns retry policy (adapters surface AdapterError with
    // status + retry-after): retry the rate-limit/transport class a few
    // times, pacing to the server's retry-after when given
    const sendWithRetry = async (input: unknown, question: unknown) => {
      const requestCtx =
        provider.id === "djev" ? { ...ctx, operationId: crypto.randomUUID() } : ctx;
      let name = ASKED;
      for (let attempt = 0; ; attempt++) {
        try {
          const t0 = performance.now();
          const response = await adapter.send(
            { model_id: deployment.endpoint, items: [{ item_id: name, input, question }] },
            requestCtx,
          );
          // only the try that answered: failed tries and waits say nothing about the model
          return { response, latencyMs: performance.now() - t0 };
        } catch (err) {
          if (
            err instanceof AdapterError &&
            // SubQ Snap answers 502 to most pictures, free of charge, and always the same way
            // for the same request. Another name for the question gets a new chance; the model
            // does not see the name (same tokens, same probabilities).
            attempt < (err.status === 502 ? 40 : 4) &&
            (err.status === 429 ||
              err.status === 425 ||
              err.status === 503 ||
              err.status === 502 ||
              err.status === 504 ||
              // the name lookup failed here, so nothing was sent
              err.message.includes("EAI_AGAIN") ||
              err.retryAfterMs)
          ) {
            const wait = err.retryAfterMs ?? (err.status === 502 ? 500 : 3000);
            await new Promise((resolve) => setTimeout(resolve, wait));
            if (err.status === 502) name = `${ASKED}${attempt + 1}`;
            continue;
          }
          throw err;
        }
      }
    };
    const writer = new RunWriter(identity, {
      kind: "hosted",
      provider: provider.id,
      // the resolved call, recorded on the run: bench.git_sha is HEAD, which
      // need not hold the catalog entry yet
      endpoint: deployment.endpoint,
      adapter: deployment.adapter,
    });
    const revisions = new Set<string>();
    for (const item of suite.items) {
      try {
        const { response, latencyMs } = await sendWithRetry(
          inputs.get(item.item_id),
          askedQuestion(suite.meta.id, item.question),
        );
        if (typeof response.served_version === "string") revisions.add(response.served_version);
        const result = response.results[0];
        const prediction = result?.prediction ?? null;
        const scored = scorer.scoreItem(item, prediction);
        // the provider's own accounting is the measured cost — never $0 for
        // metered endpoints (usage.cost when present; tokens always recorded)
        const usage = usageOf(response.usage);
        // a success needs a result row; a missing one carries no identity
        const failure = result ? (result.error ?? null) : "missing result";
        writer.push({
          ...identityOf(failure, {
            deployment: deployment.id,
            model_version: deployment.version,
            observed_revision:
              typeof response.served_version === "string" ? response.served_version : null,
            implementation,
            route: {
              kind: "hosted",
              provider: provider.id,
              adapter: deployment.adapter,
              endpoint: deployment.endpoint,
              base_url: ctx.baseUrl,
              // the pinned slug, else the endpoint (also the request model_id)
              wire_model: ctx.model ?? deployment.endpoint,
              params: deployment.params ?? null,
            },
            track: suite.meta.track,
            item_id: item.item_id,
            lang: item.lang,
            input: item.input,
            question: askedQuestion(suite.meta.id, item.question),
          }),
          item_id: item.item_id,
          lang: item.lang,
          prediction,
          gold: item.gold,
          correct: failure === null && scored.correct,
          score: scored.score,
          prob: result?.prob ?? null,
          probs: probsOf(result),
          choice_options:
            item.question.type === "choice" ? (item.question.options ?? undefined) : undefined,
          latency_ms: Math.round(latencyMs),
          compute_ms: response.compute_ms || null,
          cost_usd: usage.cost_usd,
          usage: usage.tokens,
          error: failure,
        });
      } catch (err) {
        if (err instanceof AdapterError) {
          writer.push({
            item_id: item.item_id,
            lang: item.lang,
            prediction: null,
            gold: item.gold,
            correct: false,
            score: null,
            prob: null,
            latency_ms: null,
            compute_ms: null,
            cost_usd: 0,
            usage: null,
            error: `adapter: ${err.message}`,
          });
          continue;
        }
        throw err;
      }
    }
    const written = await writer.write({
      served_version: revisions.size === 1 ? [...revisions][0] : null,
      status: statusOf(writer.snapshot()),
      totals: totalsOf(writer.snapshot()),
    });
    console.log(`run ${writer.runId} written (${written.metaPath})`);
    return;
  }

  // local: talk to the island over HTTP; feasibility first (R2)
  const island = deployment.runner.replace(/-/g, "_").toUpperCase();
  const baseUrl = process.env[`${ENV_URL_PREFIX}${island}`];
  if (!baseUrl) {
    const written = await RunWriter.writeDeferred(
      identity,
      { kind: "local", machine: "seoul", runtime: deployment.runtime },
      `no ${ENV_URL_PREFIX}${island} URL configured (start the runner: runners/${deployment.runner})`,
      opts.root,
    );
    console.log(`deferred run written (${written.metaPath})`);
    return;
  }
  const end = { baseUrl };
  let info: RunnerInfoOut | null = null;
  try {
    info = await fetchInfo(end);
  } catch (err) {
    if (err instanceof RunnerUnavailableError) {
      const written = await RunWriter.writeDeferred(
        identity,
        { kind: "local", machine: "seoul", runtime: deployment.runtime },
        `runner unreachable: ${err.message}`,
        opts.root,
      );
      console.log(`deferred run written (${written.metaPath})`);
      return;
    }
    throw err;
  }
  const envMachine = process.env.ZSIB_MACHINE?.trim();
  const machine = envMachine || matchMachine(info, catalog.machines);
  if (!machine) {
    throw new Error(`runner host fingerprint ${info.host.hostname} matches no catalog machine`);
  }
  // resource gate: requirements vs machine (deferred with reason when short)
  const machineSpec = catalog.machines.find((m) => m.id === machine);
  if (!machineSpec) {
    throw new Error(`ZSIB_MACHINE=${machine} matches no catalog machine`);
  }
  const requires = deployment.requires;
  const vramTotal = machineSpec?.gpus.reduce((s, g) => s + g.vram_gb, 0) ?? 0;
  if (requires?.vram_gb != null && requires.vram_gb > vramTotal) {
    const written = await RunWriter.writeDeferred(
      identity,
      { kind: "local", machine, runtime: deployment.runtime },
      `requires vram_gb ${requires.vram_gb} > ${vramTotal} on ${machine}`,
      opts.root,
    );
    console.log(`deferred run written (${written.metaPath})`);
    return;
  }
  // wire model_id: the catalog model id, except a model with several
  // deployments on one runner (laya's two modes) is addressed by deployment id
  const wireId =
    model.deployments.filter((d) => d.runner === deployment.runner).length > 1
      ? deployment.id
      : model.id;
  // /info is a startup snapshot. A restarted runner can serve a different checkpoint.
  const revisions = new Set<string | null>();
  const where = { kind: "local" as const, machine, runtime: deployment.runtime as unknown };
  const writer = new RunWriter(identity, where);
  for (const item of suite.items) {
    try {
      const { response, latencyMs } = await sendTrack(end, suite.meta.track, {
        model_id: wireId,
        items: [
          {
            item_id: item.item_id,
            input: inputs.get(item.item_id),
            question: askedQuestion(suite.meta.id, item.question),
          },
        ],
      });
      if (response.model_id !== wireId)
        throw new RunnerUnavailableError("unexpected response model");
      // The catalog declares a default device; the runner says which one it used.
      if (response.served_runtime) where.runtime = response.served_runtime;
      const revision =
        typeof response.served_version === "string" && response.served_version.trim()
          ? response.served_version
          : null;
      revisions.add(revision);
      const result = response.results.find((r) => r.item_id === item.item_id);
      const prediction = result?.prediction ?? null;
      const scored = scorer.scoreItem(item, prediction);
      const failure = result ? (result.error ?? null) : "missing result";
      writer.push({
        ...identityOf(failure, {
          deployment: deployment.id,
          model_version: deployment.version,
          observed_revision: revision,
          implementation,
          route: {
            kind: "local",
            runner: deployment.runner,
            protocol: info.protocol,
            machine,
            wire_model: wireId,
            runtime: deployment.runtime,
            served_runtime: response.served_runtime,
          },
          track: suite.meta.track,
          item_id: item.item_id,
          lang: item.lang,
          input: item.input,
          question: askedQuestion(suite.meta.id, item.question),
        }),
        item_id: item.item_id,
        lang: item.lang,
        prediction,
        gold: item.gold,
        correct: failure === null && scored.correct,
        score: scored.score,
        prob: result?.prob ?? null,
        probs: probsOf(result),
        choice_options:
          item.question.type === "choice" ? (item.question.options ?? undefined) : undefined,
        latency_ms: Math.round(latencyMs),
        compute_ms: response.compute_ms || null,
        cost_usd: 0,
        usage: null,
        error: failure,
      });
    } catch (err) {
      if (err instanceof RunnerUnavailableError) {
        writer.push({
          item_id: item.item_id,
          lang: item.lang,
          prediction: null,
          gold: item.gold,
          correct: false,
          score: null,
          prob: null,
          latency_ms: null,
          compute_ms: null,
          cost_usd: 0,
          usage: null,
          error: `runner: ${err.message}`,
        });
        continue;
      }
      throw err;
    }
  }
  const written = await writer.write({
    status: statusOf(writer.snapshot()),
    served_version: revisions.size === 1 ? ([...revisions][0] ?? null) : null,
    totals: totalsOf(writer.snapshot()),
  });
  console.log(`run ${writer.runId} written on ${machine} (${written.metaPath})`);
}

async function doctor(): Promise<void> {
  const catalog = loadCatalog();
  console.log(
    `catalog: ${catalog.models.length} models, ${catalog.providers.length} providers, ${catalog.machines.length} machines`,
  );
  const adapters = new Set(
    catalog.models
      .flatMap((m) => m.deployments.map((d) => (d.kind === "hosted" ? d.adapter : null)))
      .filter(Boolean),
  );
  for (const id of adapters) {
    try {
      getAdapter(id as string);
      console.log(`adapter ok: ${id}`);
    } catch {
      console.log(`adapter MISSING: ${id}`);
    }
  }
  for (const machine of catalog.machines) {
    console.log(
      `machine ${machine.id}: ${machine.cpu}, cost/h ${machine.cost_per_hour_usd ?? "unset"}`,
    );
  }
}

const [command, ...args] = process.argv.slice(2);
const flags = new Map<string, string>();
for (let i = 0; i < args.length; i++) {
  const name = args[i];
  if (name?.startsWith("--")) flags.set(name.slice(2), args[i + 1] ?? "");
}

switch (command) {
  case "run": {
    const deployment = flags.get("deployment");
    const suite = flags.get("suite") ?? "decision/mixed-pool";
    if (!deployment) throw new Error("usage: bench run --deployment <id> [--suite <track/id>]");
    await runDeployment(deployment, suite, { root: flags.get("root") });
    break;
  }
  case "canary": {
    const deployment = flags.get("deployment");
    const track = flags.get("track") ?? "decision";
    if (!deployment) throw new Error("usage: bench canary --deployment <id> [--track decision]");
    await runDeployment(deployment, `${track}/canary`, { root: flags.get("root") });
    break;
  }
  case "doctor":
    await doctor();
    break;
  default:
    console.log(
      "zsib-bench — commands: run --deployment <id> --suite <id> | canary --deployment <id> | doctor",
    );
}
