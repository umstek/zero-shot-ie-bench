// openrouter adapters. The systemone contract rides OpenRouter's
// /api/v1/systemone router (same {model, state, questions} wire as TypeSafe,
// per legacy/engines/jev_client.py + openrouter_client.py).
import { isExtraction, sendOpenrouterExtraction } from "./extract.ts";
import { sendSystemone } from "./systemone.ts";
import type { Adapter } from "./types.ts";

export { rerank } from "./rerank.ts";

/** The System One router — same {model, state, questions} wire as TypeSafe
 *  (engines/jev_client.py is the contract), so this delegates to the shared
 *  implementation; only the URL and bearer differ. */
export const systemone: Adapter = {
  id: "openrouter.systemone",
  send: (req, ctx) =>
    isExtraction(req)
      ? sendOpenrouterExtraction(req, ctx)
      : sendSystemone(req, ctx, {
          url: `${ctx.baseUrl}/systemone`,
          bearer: ctx.auth.OPENROUTER_API_KEY,
          provider: "openrouter",
        }),
};

/** Decisions v1 preserves the keyed answers used by System One. */
export const decisions: Adapter = {
  id: "openrouter.decisions",
  send: (req, ctx) =>
    sendSystemone(req, ctx, {
      url: `${ctx.baseUrl}/decisions`,
      bearer: ctx.auth.OPENROUTER_API_KEY,
      provider: "openrouter",
    }),
};
