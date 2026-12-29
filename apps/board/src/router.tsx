import {
  createRootRoute,
  createRoute,
  createRouter,
  Link,
  notFound,
  Outlet,
  type RouterHistory,
  redirect,
  useRouterState,
} from "@tanstack/react-router";
import { Suspense, useEffect } from "react";
import { FeedbackSection } from "./components/feedback";
import { fmtDate } from "./lib/format";
import { JOBS } from "./lib/jobs";
import { pageMeta } from "./lib/seo";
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

const NAV = [
  { to: "/", label: "Overview", exact: true },
  { to: "/results/$job", label: "Results", exact: false },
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
  const inResults = useRouterState({ select: (s) => s.location.pathname.startsWith("/results") });
  return (
    <nav className="nav">
      <Link to="/" className="brand">
        zsib <span className="version">v2</span>
      </Link>
      {NAV.map((item) => (
        <Link
          key={item.to}
          to={item.to}
          params={{ job: "text" }}
          activeOptions={{ exact: item.exact }}
          activeProps={{ className: "active" }}
          className={inResults && item.label === "Results" ? "active" : undefined}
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

/** Keeps the tab title in step while one moves around; the served HTML has the same one. */
function RouteTitle() {
  const pathname = useRouterState({ select: (s) => s.location.pathname });
  const data = useBoardData();
  useEffect(() => {
    document.title = pageMeta(pathname, data).title;
  }, [pathname, data]);
  return null;
}

/** A wrong address has nothing to comment on. */
function PageFeedback() {
  const pathname = useRouterState({ select: (s) => s.location.pathname });
  const data = useBoardData();
  return pageMeta(pathname, data).missing ? null : <FeedbackSection />;
}

function NotFound() {
  return (
    <section className="card">
      <h1>Page not found</h1>
      <p>There is no page at this address.</p>
      <p>
        <Link to="/">See the best models</Link>, or{" "}
        <Link to="/results/$job" params={{ job: "text" }}>
          all results
        </Link>
        .
      </p>
    </section>
  );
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
  return (
    <div className="shell">
      <Nav />
      <V1Nav />
      <main>
        <Suspense fallback={<p className="loading">Loading lake data…</p>}>
          <Outlet />
        </Suspense>
      </main>
      <Suspense fallback={null}>
        <RouteTitle />
      </Suspense>
      <Suspense fallback={null}>
        <PageFeedback />
      </Suspense>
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
  notFoundComponent: NotFound,
  errorComponent: RootError,
});

// The host serves every page at an address that ends in "/", so links must too.
// The type says "never" so that code can still write `to="/about"`.
const trailingSlash = "always" as string as "never";

/** Router factory: the browser entry uses the default history; the build-time
 *  prerenderer passes a memory history per rendered path. */
export function createAppRouter(history?: RouterHistory) {
  return createRouter({ routeTree, history, trailingSlash });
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

const resultsRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/results",
  beforeLoad: () => {
    throw redirect({ to: "/results/$job", params: { job: "text" } });
  },
});
// ?at= says where the model runs
const jobRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/results/$job",
  beforeLoad: ({ params }) => {
    if (!JOBS.some((j) => j.id === params.job)) throw notFound();
  },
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

export const router = createRouter({ routeTree, trailingSlash });

declare module "@tanstack/react-router" {
  interface Register {
    router: typeof router;
  }
}
