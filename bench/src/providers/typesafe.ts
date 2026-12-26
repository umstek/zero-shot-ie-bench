// typesafe.systemone — direct System One (Jev). The catalog's provider
// base_url IS the endpoint (https://api.typesafe.ai/v1/systemone), so the
// request goes to ctx.baseUrl verbatim with Bearer TYPESAFE_API_KEY;
// engines/jev_client.py is the wire contract.
//
// The CLI and tryer pass the pinned api_slug for URL endpoints.
import type { TrackRequestOut, TrackResponseOut } from "@zsib/schema";
import { sendSystemone } from "./systemone.ts";
import type { Adapter, AdapterContext } from "./types.ts";

export const systemone: Adapter = {
  id: "typesafe.systemone",
  send: (req: TrackRequestOut, ctx: AdapterContext): Promise<TrackResponseOut> =>
    sendSystemone(req, ctx, {
      url: ctx.baseUrl,
      bearer: ctx.auth.TYPESAFE_API_KEY,
      provider: "typesafe",
    }),
};
