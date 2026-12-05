import * as Alchemy from "alchemy";
import * as Cloudflare from "@alchemy.run/cloudflare";
import * as Effect from "effect/Effect";

const ACCOUNT_ID = "84852d6800f7db35978215369b76b2b7";

export default Alchemy.Stack(
  "zero-shot-ie-bench",
  {
    providers: Cloudflare.providers(),
    state: Cloudflare.state({ accountId: ACCOUNT_ID }),
  },
  Effect.gen(function* () {
    const stage = yield* Alchemy.Stage;
    if (stage !== "staging" && stage !== "production") {
      throw new Error(`Unsupported stage "${stage}" (expected "staging" or "production").`);
    }

    const isProd = stage === "production";
    const site = yield* Cloudflare.Worker("ZsibSite", {
      name: isProd ? "zsib" : "zsib-staging",
      domain: isProd ? "zsib.umstek.com" : "zsib.staging.umstek.com",
      workersDev: false,
      compatibility: {
        date: "2026-11-23",
      },
      assets: {
        directory: "./dist-site",
        htmlHandling: "auto-trailing-slash",
        notFoundHandling: "single-page-application",
      },
    });

    return {
      url: site.url,
    };
  }),
);
