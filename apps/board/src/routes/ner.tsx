import { Link } from "@tanstack/react-router";
import { useMemo } from "react";
import { EChart } from "../charts/echart";
import { compareNerEntries, type NerEntry, nerF1BarOption, nerSpanF1 } from "../charts/options";
import { fmtDate, fmtMs, fmtPct, platformOf } from "../lib/format";
import { latestSuiteRun } from "../lib/latest";
import { useBoardData } from "../queries/data";
import type { Deployment, NerMetrics } from "../types";

// /ner — the extraction track on ner/graded-pool (span-triple gold): strict
// span micro-F1 beside document exact match. One row per deployment, its
// latest run with a document exact score — the same selection rule every other
// board view uses. Partial runs qualify: errored documents count as misses
// there, while their span metrics stay unavailable.

function spanStatus(ner: NerMetrics | undefined): string {
  switch (ner?.status) {
    case "scored":
      return ner.strict.f1 == null ? "Unscored: no spans" : "Scored";
    case "summary":
      return "Summary only: no predictions recorded";
    case "invalid":
      return `Invalid output: ${ner.invalid_documents} of ${ner.documents} documents`;
    case "unavailable":
      return `Unavailable: ${ner.reason}`;
    default:
      return "Unavailable: not computed";
  }
}

export function NerPage() {
  const { deployments, runs } = useBoardData();

  const latest = useMemo(() => latestSuiteRun(runs, "ner/graded-pool"), [runs]);
  const byId = useMemo(
    () => new Map(deployments.map((d): [string, Deployment] => [d.deployment_id, d])),
    [deployments],
  );

  const rows = useMemo(() => {
    const out: { dep: Deployment; entry: NerEntry }[] = [];
    for (const [depId, run] of latest) {
      const dep = byId.get(depId);
      if (!dep) continue;
      out.push({
        dep,
        entry: {
          display: dep.display,
          platform: platformOf(dep),
          kind: dep.kind,
          exact: run.accuracy,
          ner: run.ner,
          documents: run.items,
          p50Ms: run.p50_ms,
          suite: run.suite,
          startedAt: run.started_at,
        },
      });
    }
    return out.sort((a, b) => compareNerEntries(a.entry, b.entry));
  }, [latest, byId]);

  const unbenched = useMemo(
    () =>
      deployments
        .filter((d) => (d.claims?.tracks ?? []).includes("ner") && !latest.has(d.deployment_id))
        .map((d) => d.display)
        .sort((a, b) => a.localeCompare(b)),
    [deployments, latest],
  );

  const option = useMemo(() => nerF1BarOption(rows.map((r) => r.entry)), [rows]);
  const eligible = rows.filter((r) => nerSpanF1(r.entry) != null).length;

  return (
    <section>
      <header className="page-head">
        <h1>NER</h1>
        <p>
          Span extraction on <code>ner/graded-pool</code>. Strict micro-F1 pools spans across
          documents. A match requires the same label and both boundaries. Document exact is the
          share of documents whose whole span set matches. Each row shows a deployment’s latest run
          with a document exact score, including partial runs. Errored documents count as misses in
          that score, and runs with errors get no span metrics.
        </p>
      </header>

      <div className="card">
        <h2>Strict span micro-F1</h2>
        <p className="muted">
          {eligible} of {rows.length} deployments have a span score. Hover over a bar for median
          latency and run date.
        </p>
        {eligible === 0 ? (
          <p className="muted">No eligible span scores.</p>
        ) : (
          <EChart option={option} height={Math.max(120, 80 + 32 * eligible)} />
        )}
      </div>

      <div className="card">
        <h2>Runs</h2>
        <p className="muted">
          Precision and recall are strict. Overlap F1 matches same-label spans that overlap, one to
          one.
        </p>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Model</th>
                <th>Kind</th>
                <th>Provider / runner</th>
                <th>Documents</th>
                <th>Document exact</th>
                <th>Precision</th>
                <th>Recall</th>
                <th>Strict F1</th>
                <th>Overlap F1</th>
                <th>Span metrics</th>
                <th>p50</th>
                <th>Run date</th>
              </tr>
            </thead>
            <tbody>
              {rows.map(({ dep, entry }) => {
                const scored = entry.ner?.status === "scored" ? entry.ner : null;
                return (
                  <tr key={dep.deployment_id}>
                    <td>
                      <Link to="/model/$" params={{ _splat: dep.model_id }}>
                        {dep.display}
                      </Link>
                    </td>
                    <td>{dep.kind}</td>
                    <td>{entry.platform}</td>
                    <td>{entry.documents}</td>
                    <td>{fmtPct(entry.exact)}</td>
                    <td>{fmtPct(scored?.strict.precision)}</td>
                    <td>{fmtPct(scored?.strict.recall)}</td>
                    <td>{fmtPct(scored?.strict.f1)}</td>
                    <td>{fmtPct(scored?.overlap.f1)}</td>
                    <td>{spanStatus(entry.ner)}</td>
                    <td>{fmtMs(entry.p50Ms)}</td>
                    <td>{fmtDate(entry.startedAt)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        {unbenched.length > 0 && (
          <p className="muted">Claim NER, not benched on this suite: {unbenched.join(" · ")}</p>
        )}
      </div>
    </section>
  );
}
