import type { Deployment, RunWithTrack } from "../types";
import { JOBS } from "./jobs";
import { allRows, highlights, modelName, resultsOf, sentence } from "./model-summary";

// Titles and descriptions of every page. The prerenderer writes them into the
// HTML and the client keeps the tab title the same while one moves around.
// Every number in them comes from the data.

export interface PageMeta {
  title: string;
  description: string;
  /** nothing to say yet: keep the page out of search engines */
  noindex?: boolean;
  /** there is no such page */
  missing?: boolean;
  /** the day of the newest result on the page */
  modified?: string;
  /** the way to this page, for search engines */
  trail?: { name: string; path: string }[];
}

export interface SiteData {
  deployments: Deployment[];
  runs: RunWithTrack[];
}

const FIXED: Record<string, PageMeta> = {
  "/questions": {
    title: "Can you beat the AI models? Answer the benchmark questions | zsib",
    description:
      "Every question of the benchmark, with its text, picture, sound or video. Answer them, see where you would rank among the models, and challenge an answer you disagree with.",
  },
  "/about": {
    title: "How the zero-shot benchmark works, and what the words mean | zsib",
    description:
      "The kinds of zero-shot models zsib tests, how each kind is tested, and plain explanations of words like recall, strict F1 and p95.",
  },
  "/v1": {
    title: "Version 1: decision model picks | zsib",
    description:
      "The first version of the benchmark: which decision system is cheapest at 90% accuracy, fastest on a CPU, and best on rare languages.",
  },
  "/v1/explore": {
    title: "Version 1: explore every deployment | zsib",
    description:
      "All decision-system deployments of the first version, with accuracy, p50 latency and measured price per 1,000 items.",
  },
  "/v1/compare": {
    title: "Version 1: speed, price and accuracy charts | zsib",
    description:
      "Charts of the first version: speed against accuracy, price against accuracy, cost against speed, and results per language.",
  },
  "/v1/ner": {
    title: "Version 1: NER results by strict F1 | zsib",
    description: "Name finding in the first version of the benchmark, ranked by strict micro-F1.",
  },
};

const NOT_FOUND: PageMeta = {
  title: "Page not found | zsib",
  description: "There is no page at this address.",
  noindex: true,
  missing: true,
};

export const cleanPath = (path: string) => (path === "/" ? path : path.replace(/\/+$/, ""));

const newest = (runs: RunWithTrack[]) =>
  runs.length > 0
    ? new Date(Math.max(...runs.map((r) => Date.parse(r.started_at) || 0)))
        .toISOString()
        .slice(0, 10)
    : undefined;

/** Search engines cut a description at about 160 characters: end at a whole sentence. */
function fit(sentences: string[], most = 165): string {
  let text = "";
  for (const s of sentences) {
    if (text && text.length + 1 + s.length > most) break;
    text = text ? `${text} ${s}` : s;
  }
  return text;
}

let last: { data: SiteData; rows: ReturnType<typeof allRows> } | null = null;
const rowsOf = (data: SiteData) => {
  if (last?.data !== data) last = { data, rows: allRows(data.deployments, data.runs) };
  return last.rows;
};

export function pageMeta(address: string, data: SiteData): PageMeta {
  const path = cleanPath(address);
  const fixed = FIXED[path];
  if (fixed) return fixed;
  const rows = rowsOf(data);
  const tested = (of: typeof rows) => new Set(of.map((r) => r.deployment.model_id)).size;
  const home = { name: "zsib", path: "/" };

  if (path === "/")
    return {
      title: "Best zero-shot AI models compared: labels, NER, pictures, sound | zsib",
      description: `${tested(rows)} models, the same questions, no training. See which one is best for text classification, finding names, invoices, pictures, sound and video, with speed and price.`,
      modified: newest(data.runs),
    };

  const job = JOBS.find((j) => path === `/results/${j.id}`);
  if (job) {
    const mine = rows.filter(job.has);
    const ids = new Set(mine.map((r) => r.deployment.deployment_id));
    const suites: readonly string[] = job.suites;
    return {
      title: `${job.headline}: ${tested(mine)} tested | zsib`,
      description: `${job.hint} ${tested(mine)} models compared by right answers, speed and price, in the cloud, on a GPU and on a laptop.`,
      modified: newest(data.runs.filter((r) => ids.has(r.deployment) && suites.includes(r.suite))),
      trail: [home, { name: job.headline, path }],
    };
  }

  if (path.startsWith("/model/")) {
    const id = path.slice("/model/".length);
    const own = data.deployments.filter((d) => d.model_id === id);
    const first = own[0];
    if (!first) return NOT_FOUND;
    const name = modelName(id, data.deployments);
    const ids = new Set(own.map((d) => d.deployment_id));
    const runs = data.runs.filter(
      (r) =>
        ids.has(r.deployment) &&
        r.accuracy != null &&
        r.status !== "failed" &&
        r.status !== "deferred",
    );
    const best = highlights(resultsOf(id, rows)).map(sentence);
    return {
      title: `${name} by ${first.org}: accuracy, speed and price | zsib`,
      description:
        best.length > 0
          ? fit([`${name}, tested.`, ...best])
          : `${name} by ${first.org}: test results, speed and ways to run it.`,
      noindex: runs.length === 0 || undefined,
      modified: newest(runs),
      trail: [home, { name, path }],
    };
  }
  return NOT_FOUND;
}

/** Structured data: the benchmark as a dataset, and where a page sits in the site. */
export function structuredData(address: string, meta: PageMeta, origin: string): object[] {
  const url = (path: string) => `${origin}${path === "/" ? "/" : `${path}/`}`;
  if (cleanPath(address) === "/")
    return [
      {
        "@context": "https://schema.org",
        "@type": "Dataset",
        name: "zsib: zero-shot decision, name-finding and extraction benchmark",
        description: `${meta.description} Every question, answer and run is open.`,
        url: url("/"),
        sameAs: "https://github.com/umstek/zero-shot-ie-bench",
        license: "https://github.com/umstek/zero-shot-ie-bench/blob/main/LICENSE",
        isAccessibleForFree: true,
        version: "2",
        dateModified: meta.modified,
        creator: { "@type": "Person", name: "umstek", url: "https://github.com/umstek" },
        keywords: [
          "zero-shot classification",
          "named entity recognition",
          "information extraction",
          "reranking",
          "benchmark",
        ],
        distribution: [
          "deployments",
          "decision.runs",
          "ner.runs",
          "typed-extract.runs",
          "questions",
        ].map((file) => ({
          "@type": "DataDownload",
          name: file,
          encodingFormat: "application/json",
          contentUrl: `${origin}/data/${file}.json`,
        })),
      },
    ];
  if (!meta.trail || meta.noindex) return [];
  return [
    {
      "@context": "https://schema.org",
      "@type": "BreadcrumbList",
      itemListElement: meta.trail.map((step, i) => ({
        "@type": "ListItem",
        position: i + 1,
        name: step.name,
        item: url(step.path),
      })),
    },
  ];
}
