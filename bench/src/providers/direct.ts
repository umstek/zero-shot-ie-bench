// Hosts speaking the keyed System One wire. Keep each credential scoped to
// its own adapter, even when the provider uses a different path.
import { sendSystemone } from "./systemone.ts";
import { type Adapter, AdapterError } from "./types.ts";

function direct(provider: string, key: string, contract = "systemone"): Adapter {
  return {
    id: `${provider}.${contract}`,
    send(req, ctx) {
      let url = ctx.baseUrl;
      let model = ctx.model;
      if (provider === "bailian") {
        const workspace = ctx.auth.DASHSCOPE_WORKSPACE_ID ?? "";
        const region = ctx.auth.DASHSCOPE_REGION ?? "";
        if (
          !/^[a-zA-Z0-9-]+$/.test(workspace) ||
          !["ap-southeast-1", "cn-beijing", "us-east-1"].includes(region)
        ) {
          throw new AdapterError("Invalid DashScope workspace or region", 400, null);
        }
        url = `https://${workspace}.${region}.maas.aliyuncs.com/compatible-mode/v1/systemone`;
      }
      if (provider === "foundry") {
        const resource = ctx.auth.AZURE_FOUNDRY_RESOURCE ?? "";
        if (!/^[a-zA-Z0-9-]+$/.test(resource))
          throw new AdapterError("Invalid Foundry resource", 400, null);
        url = `https://${resource}.services.ai.azure.com/providers/microsoft/v1/systemone`;
        model = ctx.auth.AZURE_DECISION_DEPLOYMENT;
      }
      // Direct Djev requests use a billing operation id. An Idempotency-Key
      // would select the asynchronous durable contract instead.
      let group = 0;
      return sendSystemone(
        req,
        { ...ctx, model },
        {
          url,
          provider,
          bearer: provider === "foundry" ? undefined : ctx.auth[key],
          headers:
            provider === "foundry"
              ? () => ({ "api-key": ctx.auth[key] ?? "" })
              : provider === "djev"
                ? () => ({
                    Prefer: "low-latency",
                    "X-Djev-Operation-Id": ctx.operationId
                      ? `${ctx.operationId}_${group++}`
                      : crypto.randomUUID(),
                  })
                : undefined,
        },
      );
    },
  };
}

export const directAdapters = [
  direct("modaic", "MODAIC_API_KEY"),
  direct("meragpt", "MERAGPT_API_KEY"),
  direct("bespoke", "BESPOKE_API_KEY"),
  direct("subquadratic", "SUBQ_API_KEY"),
  direct("vercel", "AI_GATEWAY_API_KEY"),
  direct("bailian", "DASHSCOPE_API_KEY"),
  direct("upstage", "UPSTAGE_API_KEY"),
  direct("digitalocean", "DIGITALOCEAN_MODEL_ACCESS_KEY"),
  direct("foundry", "AZURE_FOUNDRY_API_KEY"),
  direct("hanzo", "HANZO_API_KEY", "decisions"),
  direct("djev", "DJEV_API_KEY", "request"),
];
