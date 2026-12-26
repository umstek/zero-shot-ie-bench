// registry: catalog deployment.adapter → adapter module. The bench CLI and
// apps/cloud import from here (docs/plan/03 rule 5).
import { directAdapters } from "./direct.ts";
import { extractionAdapters } from "./extract.ts";
import { chat as fastinoChat, systemone as fastinoSystemone } from "./fastino.ts";
import {
  decisions,
  rerank as openrouterRerank,
  systemone as openrouterSystemone,
} from "./openrouter.ts";
import { rerankAdapters } from "./rerank.ts";
import { snowflake } from "./snowflake.ts";
import { specializedAdapters } from "./specialized.ts";
import { generate as typellmGenerate } from "./typellm.ts";
import type { Adapter } from "./types.ts";
import { systemone as typesafeSystemone } from "./typesafe.ts";
import { clef as workersaiClef } from "./workersai.ts";

const adapters = new Map<string, Adapter>();
for (const adapter of [
  decisions,
  openrouterSystemone,
  openrouterRerank,
  typesafeSystemone,
  workersaiClef,
  fastinoSystemone,
  fastinoChat,
  typellmGenerate,
  snowflake,
  ...extractionAdapters,
  ...directAdapters,
  ...specializedAdapters,
  ...rerankAdapters,
]) {
  if (adapters.has(adapter.id)) throw new Error(`Duplicate adapter ${adapter.id}`);
  adapters.set(adapter.id, adapter);
}

export function getAdapter(id: string): Adapter {
  const adapter = adapters.get(id);
  if (!adapter) throw new Error(`no adapter registered for "${id}"`);
  return adapter;
}

export type { Adapter, AdapterContext, HostedParams } from "./types.ts";
export { AdapterError } from "./types.ts";
export { endpointIsUrl } from "./wire.ts";
