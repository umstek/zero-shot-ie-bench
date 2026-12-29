import {
  createRootRoute,
  createRoute,
  createRouter,
  Link,
  Outlet,
  type RouterHistory,
  useRouterState,
} from "@tanstack/react-router";
import { Suspense, useEffect } from "react";
import { FeedbackSection } from "./components/feedback";
import { fmtDate } from "./lib/format";
import { JOBS } from "./lib/jobs";
import { useBoardData } from "./queries/data";
import { ComparePage } from "./routes/compare";
import { ExplorerPage } from "./routes/explore";
import { HomePage } from "./routes/home";
import { ModelPage } from "./routes/model.$id";
import { NerPage } from "./routes/ner";
import { OverviewPage } from "./routes/overview";
import { PicksPage } from "./routes/picks";
import { QuestionsPage } from "./routes/questions";
import { ResultsPage } from "./routes/results";

// Code-based route tree (no codegen step): the component files live in
// src/routes/ with the planned names, registered here. Planned-but-unbuilt
// views live in docs/board-roadmap.md — no stub pages on the site.

/** Per-route <title>/description — shared by the client title effect and the
 *  build-time prerenderer so SPA navigation and served HTML always agree. */
export const ROUTE_META: Record<string, { title: string; description: string }> = {
  "/": {
    title: "zsib v2 — zero-shot IE & decision benchmark",
    description:
      "Open benchmark of zero-shot decision, reranking, name-finding and field-reading models: accuracy, speed and measured price in the cloud, on a GPU and on a laptop.",
  },
  "/results": {
    title: "zsib v2 — all results",
    description:
      "Every version 2 result in sortable tables: right answers, speed, price and memory for cloud and self-hosted models.",
  },
  ...Object.fromEntries(
    JOBS.map((j) => [
      `/results/${j.id}`,
      {
        title: `zsib v2 — ${j.title.toLowerCase()}`,
        description: `Which model is best? ${j.title}: right answers, speed, price and memory for cloud and self-hosted models.`,
      },
    ]),
  ),
  "/questions": {
    title: "zsib — answer the questions yourself",
    description:
      "Every question of the benchmark, with its text, picture, sound or video. Answer them, see where you would rank among the models, and challenge an answer you disagree with.",
  },
  "/about": {
    title: "zsib — what is tested and how",
    description:
      "The kinds of zero-shot models zsib covers, how each kind is tested, and what the terms mean.",
  },
  "/v1": {
    title: "zsib v1 — decision system picks",
    description:
      "Which decision system is cheapest at ≥90% accuracy, fastest on CPU, best on rare languages — answered from measured runs.",
  },
  "/v1/explore": {
    title: "zsib v1 — deployment explorer",
    description:
      "All benchmarked decision-system deployments with accuracy, p50 latency and measured price per 1k items, faceted in memory.",
  },
  "/v1/compare": {
    title: "zsib v1 — charts: speed, price, accuracy, languages",
    description:
      "Cross-deployment charts: speed vs accuracy, price vs accuracy, cost vs speed with Pareto frontiers, and per-language support.",
  },
  "/v1/ner": {
    title: "zsib v1 — NER: strict micro-F1",
    description:
      "Span extraction on the graded pool: strict micro-F1 per system, ranked, from measured runs.",
  },
};

const NAV = [
  { to: "/", label: "Overview", exact: true },
  { to: "/results", label: "Results", exact: false },
  { to: "/questions", label: "Questions", exact: false },
  { to: "/about", label: "About", exact: false },
  { to: "/v1", label: "Version 1", exact: false },
] as const;

/** The first benchmark, kept as it was under /v1. */
const V1_NAV = [
  { to: "/v1", label: "Picks", exact: true },
  { to: "/v1/explore", label: "Explorer", exact: false },
  { to: "/v1/compare", label: "Charts", exact: false },
  { to: "/v1/ner", label: "NER", exact: false },
] as const;

function Nav() {
  return (
    <nav className="nav">
      <Link to="/" className="brand">
        zsib <span className="version">v2</span>
      </Link>
      {NAV.map((item) => (
        <Link
          key={item.to}
          to={item.to}
          activeOptions={{ exact: item.exact }}
          activeProps={{ className: "active" }}
        >
          {item.label}
        </Link>
      ))}
      <a href="/try/">Try it</a>
      <a
        href="https://github.com/umstek/zero-shot-ie-bench"
        className="nav-github"
        target="_blank"
        rel="noreferrer"
        aria-label="GitHub repository"
        title="GitHub"
      >
        <svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
          <path d="M12 0C5.37 0 0 5.37 0 12c0 5.31 3.435 9.795 8.205 11.385.6.105.825-.255.825-.57 0-.285-.015-1.23-.015-2.235-3.015.555-3.795-.735-4.035-1.41-.135-.345-.72-1.41-1.23-1.695-.42-.225-1.02-.78-.015-.795.945-.015 1.62.87 1.845 1.23 1.08 1.815 2.805 1.305 3.495.99.105-.78.42-1.305.765-1.605-2.67-.3-5.46-1.335-5.46-5.925 0-1.305.465-2.385 1.23-3.225-.12-.3-.54-1.53.12-3.18 0 0 1.005-.315 3.3 1.23.96-.27 1.98-.405 3-.405s2.04.135 3 .405c2.295-1.56 3.3-1.23 3.3-1.23.66 1.65.24 2.88.12 3.18.765.84 1.23 1.905 1.23 3.225 0 4.605-2.805 5.625-5.475 5.925.435.375.81 1.095.81 2.22 0 1.605-.015 2.895-.015 3.3 0 .315.225.69.825.57A12.02 12.02 0 0 0 24 12c0-6.63-5.37-12-12-12z" />
        </svg>
        GitHub
      </a>
    </nav>
  );
}

function V1Nav() {
  const pathname = useRouterState({ select: (s) => s.location.pathname });
  if (!/^\/v1(\/|$)/.test(pathname)) return null;
  return (
    <div className="v1-bar">
      <span className="muted">
        Version 1, the first set of questions. <Link to="/">See the current results.</Link>
      </span>
      <nav className="nav">
        {V1_NAV.map((item) => (
          <Link
            key={item.to}
            to={item.to}
            activeOptions={{ exact: item.exact }}
            activeProps={{ className: "active" }}
          >
            {item.label}
          </Link>
        ))}
      </nav>
    </div>
  );
}

/** Keeps the tab title in sync with SPA navigation (model pages refine it
 *  themselves once their data resolves). */
function useRouteTitle() {
  const pathname = useRouterState({ select: (s) => s.location.pathname });
  useEffect(() => {
    const meta = ROUTE_META[pathname];
    document.title =
      meta?.title ??
      (pathname.startsWith("/model/") ? "model — zsib board" : "zsib — decision board");
  }, [pathname]);
}

/** "data as of <date> · N runs" — the freshest run in the lake. */
function DataStamp() {
  const { runs } = useBoardData();
  const latest = runs.reduce((max, r) => Math.max(max, Date.parse(r.started_at) || 0), 0);
  return (
    <>
      Data as of {latest ? fmtDate(new Date(latest).toISOString()) : "—"} · {runs.length} runs.
    </>
  );
}

function RootLayout() {
  useRouteTitle();
  return (
    <div className="shell">
      <Nav />
      <V1Nav />
      <main>
        <Suspense fallback={<p className="loading">Loading lake data…</p>}>
          <Outlet />
        </Suspense>
      </main>
      <FeedbackSection />
      <footer className="muted">
        Static board over <code>build/*.json</code> (packages/lake). No backend; refresh data with{" "}
        <code>bun run lake</code>.{" "}
        <Suspense fallback={null}>
          <DataStamp />
        </Suspense>
      </footer>
    </div>
  );
}

function RootError({ error }: { error: unknown }) {
  return (
    <section className="card error">
      <h1>Something broke</h1>
      <pre>{error instanceof Error ? error.message : String(error)}</pre>
      <p className="muted">
        If the message says the data files are missing, generate them with <code>bun run lake</code>{" "}
        at the repo root, then reload.
      </p>
    </section>
  );
}

const rootRoute = createRootRoute({
  component: RootLayout,
  errorComponent: RootError,
});

/** Router factory: the browser entry uses the default history; the build-time
 *  prerenderer passes a memory history per rendered path. */
export function createAppRouter(history?: RouterHistory) {
  return createRouter({ routeTree, history });
}

const overviewRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/about",
  component: OverviewPage,
});
const picksRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/v1",
  component: PicksPage,
});
const exploreRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/v1/explore",
  component: ExplorerPage,
});
const compareRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/v1/compare",
  component: ComparePage,
});
// Splat: model ids contain "/" (fastino/gliner2.5-base), so /model/$ captures
// the whole tail and params._splat is the model_id.
const modelRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/model/$",
  component: ModelPage,
});

const nerRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/v1/ner",
  component: NerPage,
});

const homeRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/",
  component: HomePage,
});

// The first job, or one named in the address. ?at= says where the model runs.
const resultsRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/results",
  component: ResultsPage,
});
const jobRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/results/$job",
  component: ResultsPage,
});

const questionsRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/questions",
  component: QuestionsPage,
});

const routeTree = rootRoute.addChildren([
  overviewRoute,
  questionsRoute,
  picksRoute,
  exploreRoute,
  compareRoute,
  nerRoute,
  homeRoute,
  resultsRoute,
  jobRoute,
  modelRoute,
]);

export const router = createRouter({ routeTree });

declare module "@tanstack/react-router" {
  interface Register {
    router: typeof router;
  }
}
