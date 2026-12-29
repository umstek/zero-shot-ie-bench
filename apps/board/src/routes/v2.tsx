import { Link } from "@tanstack/react-router";
import { useMemo } from "react";
import { EChart } from "../charts/echart";
import { type ComparePoint, v2Points, v2ScatterOption, v2SpanPoints } from "../charts/options";
import { measuredPerItem } from "../lib/cost";
import { fmtDate, fmtMs, fmtPct, fmtUsdCompact, platformOf } from "../lib/format";
import { namesOnly, V2_SUITES, type V2Row, v2Rows } from "../lib/v2";
import { useBoardData } from "../queries/data";
import type { Run } from "../types";

// The front page: benchmark v2. Cloud, GPU and laptop results stay in separate
// tables because their speeds are not comparable.

const PLACES = [
  {
    id: "hosted",
    anchor: "cloud",
    title: "Cloud",
    note: "Speed includes the network trip and any wait at the provider.",
  },
  {
    id: "colab-l4",
    anchor: "gpu",
    title: "Local, on a GPU",
    note: "Every model ran alone on the same NVIDIA L4. Speed is the model’s own time.",
  },
  {
    id: "seoul",
    anchor: "laptop",
    title: "Local, on a laptop CPU",
    note: "Every model ran alone on the same laptop, without a GPU.",
  },
] as const;

const score = (run?: Run) =>
  run
    ? `${run.correct}/${run.items}${run.errors ? ` · ${run.errors} failed or refused` : ""}`
    : "—";

function ModelCell({ row }: { row: V2Row }) {
  return (
    <td>
      <Link to="/model/$" params={{ _splat: row.deployment.model_id }}>
        {row.deployment.display}
      </Link>
      {namesOnly(row.deployment) && " *"}
    </td>
  );
}

function ChoiceTable({ rows, hosted }: { rows: V2Row[]; hosted: boolean }) {
  const hard = rows.some((r) => r.hard);
  const pairs = rows.some((r) => r.pairs);
  return (
    <div className="table-wrap">
      <table className="data-table">
        <thead>
          <tr>
            <th>Model</th>
            <th>Provider / runner</th>
            <th>Main</th>
            {hard && <th>Harder</th>}
            {pairs && <th>Pairs</th>}
            <th>p50</th>
            <th>p95</th>
            {hosted && <th>$ / 1k</th>}
            <th>Run date</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => {
            const run = row.main ?? row.hard;
            const perItem = run && hosted ? measuredPerItem(run) : null;
            return (
              <tr key={row.key}>
                <ModelCell row={row} />
                <td>{platformOf(row.deployment)}</td>
                <td>{score(row.main)}</td>
                {hard && <td>{score(row.hard)}</td>}
                {pairs && (
                  <td>
                    {row.pairs?.pairs ? `${row.pairs.pairs.correct}/${row.pairs.pairs.total}` : "—"}
                  </td>
                )}
                <td>{fmtMs(run?.p50_ms ?? null)}</td>
                <td>{fmtMs(run?.p95_ms ?? null)}</td>
                {hosted && <td>{perItem == null ? "—" : fmtUsdCompact(perItem)}</td>}
                <td>{run ? fmtDate(run.started_at) : "—"}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

/** Speed, and for the cloud price, against one score. */
function Tradeoffs({ points, measure }: { points: ComparePoint[]; measure: string }) {
  const { speed, price } = useMemo(() => {
    const charged = points.filter((p) => p.perItem);
    return {
      speed: v2ScatterOption(points, "speed", measure),
      price: charged.length > 2 ? v2ScatterOption(charged, "price", measure) : null,
    };
  }, [points, measure]);
  if (points.length < 2) return null;
  return (
    <>
      <h4>Speed and {measure}</h4>
      <p className="muted">
        Up and to the left is better. On the dashed line, nothing else is both faster and at least
        as good. The {measure} axis may not start at zero. Hover a point for its name.
      </p>
      <EChart option={speed} height={380} />
      {price && (
        <>
          <h4>Price and {measure}</h4>
          <p className="muted">
            Only models with a measured charge. On the dashed line, nothing else is both cheaper and
            at least as good.
          </p>
          <EChart option={price} height={380} />
        </>
      )}
    </>
  );
}

function ChoiceCharts({ rows }: { rows: V2Row[] }) {
  const points = useMemo(() => v2Points(rows), [rows]);
  return <Tradeoffs points={points} measure="accuracy" />;
}

function SpanCharts({ rows, set }: { rows: V2Row[]; set: "spans" | "records" }) {
  const points = useMemo(() => v2SpanPoints(rows, set), [rows, set]);
  return <Tradeoffs points={points} measure="strict F1" />;
}

/** The parts of each place, in page order. The contents list and the headings share them. */
const PARTS = [
  ["choices", "Picking a label", (r: V2Row) => r.main || r.hard],
  ["spoken", "Spoken languages", (r: V2Row) => r.spoken],
  ["languages", "Reading other languages", (r: V2Row) => r.languages],
  ["names", "Finding names (NER)", (r: V2Row) => r.spans],
  ["details", "Finding delivery and meeting details (NER)", (r: V2Row) => r.records],
  ["fields", "Reading invoice fields", (r: V2Row) => r.fields],
  ["media", "Pictures, sound and video", (r: V2Row) => MEDIA.some(([k]) => r[k])],
] as const;

type PartId = (typeof PARTS)[number][0];

function PartHeading({ place, part }: { place: string; part: PartId }) {
  return <h3 id={`${place}-${part}`}>{PARTS.find(([id]) => id === part)?.[1]}</h3>;
}

function Contents({ places }: { places: { anchor: string; title: string; rows: V2Row[] }[] }) {
  return (
    <nav className="toc" aria-labelledby="contents">
      <strong id="contents">Contents</strong>
      <ul>
        {places.map(({ anchor, title, rows }) => (
          <li key={anchor}>
            <a href={`#${anchor}`}>{title}</a>
            <ul>
              {PARTS.filter(([, , has]) => rows.some(has)).map(([id, label]) => (
                <li key={id}>
                  <a href={`#${anchor}-${id}`}>{label}</a>
                </li>
              ))}
            </ul>
          </li>
        ))}
      </ul>
    </nav>
  );
}

function SpanTable({ rows, set }: { rows: V2Row[]; set: "spans" | "records" }) {
  const f1 = (r: V2Row) => {
    const ner = r[set]?.ner;
    return ner?.status === "scored" ? (ner.strict.f1 ?? null) : null;
  };
  const sorted = [...rows].sort((a, b) => (f1(b) ?? -1) - (f1(a) ?? -1));
  return (
    <div className="table-wrap">
      <table className="data-table">
        <thead>
          <tr>
            <th>Model</th>
            <th>Strict F1</th>
            <th>Precision</th>
            <th>Recall</th>
            <th>Whole documents right</th>
            <th>p50</th>
          </tr>
        </thead>
        <tbody>
          {sorted.map((row) => {
            const scored = row[set]?.ner;
            const ner = scored?.status === "scored" ? scored.strict : null;
            return (
              <tr key={row.key}>
                <ModelCell row={row} />
                <td>{fmtPct(ner?.f1)}</td>
                <td>{fmtPct(ner?.precision)}</td>
                <td>{fmtPct(ner?.recall)}</td>
                <td>{score(row[set])}</td>
                <td>{fmtMs(row[set]?.p50_ms ?? null)}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

const part = (n?: { correct: number; total: number }) => (n ? `${n.correct}/${n.total}` : "—");

function FieldTable({ rows }: { rows: V2Row[] }) {
  const sorted = [...rows].sort(
    (a, b) => (b.fields?.fields?.correct ?? 0) - (a.fields?.fields?.correct ?? 0),
  );
  return (
    <div className="table-wrap">
      <table className="data-table">
        <thead>
          <tr>
            <th>Model</th>
            <th>Fields right</th>
            <th>Stated fields</th>
            <th>Missing fields left empty</th>
            <th>Whole documents right</th>
            <th>p50</th>
          </tr>
        </thead>
        <tbody>
          {sorted.map((row) => (
            <tr key={row.key}>
              <ModelCell row={row} />
              <td>{part(row.fields?.fields)}</td>
              <td>{part(row.fields?.fields?.present)}</td>
              <td>{part(row.fields?.fields?.absent)}</td>
              <td>{score(row.fields)}</td>
              <td>{fmtMs(row.fields?.p50_ms ?? null)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function LanguageTable({ rows }: { rows: V2Row[] }) {
  const sorted = [...rows].sort(
    (a, b) =>
      (b.languages?.languages?.read.correct ?? 0) - (a.languages?.languages?.read.correct ?? 0) ||
      a.deployment.display.localeCompare(b.deployment.display),
  );
  return (
    <div className="table-wrap">
      <table className="data-table">
        <thead>
          <tr>
            <th>Model</th>
            <th>Right answers</th>
            <th>p50</th>
          </tr>
        </thead>
        <tbody>
          {sorted.map((row) => (
            <tr key={row.key}>
              <ModelCell row={row} />
              <td>{part(row.languages?.languages?.read)}</td>
              <td>{fmtMs(row.languages?.p50_ms ?? null)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function SpokenTable({ rows }: { rows: V2Row[] }) {
  const sorted = [...rows].sort(
    (a, b) =>
      (b.spoken?.correct ?? 0) - (a.spoken?.correct ?? 0) ||
      a.deployment.display.localeCompare(b.deployment.display),
  );
  return (
    <div className="table-wrap">
      <table className="data-table">
        <thead>
          <tr>
            <th>Model</th>
            <th>Which language</th>
            <th>What it says</th>
            <th>p50</th>
          </tr>
        </thead>
        <tbody>
          {sorted.map((row) => (
            <tr key={row.key}>
              <ModelCell row={row} />
              <td>{part(row.spoken?.languages?.which)}</td>
              <td>{part(row.spoken?.languages?.read)}</td>
              <td>{fmtMs(row.spoken?.p50_ms ?? null)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

const MEDIA = [
  ["imageHard", "Harder pictures"],
  ["image", "Easy pictures"],
  ["audio", "Sound"],
  ["video", "Video"],
] as const;

function MediaTable({ rows }: { rows: V2Row[] }) {
  const kinds = MEDIA.filter(([k]) => rows.some((r) => r[k]));
  const sorted = [...rows].sort(
    (a, b) =>
      (b.imageHard?.correct ?? -1) - (a.imageHard?.correct ?? -1) ||
      (b.image?.correct ?? -1) - (a.image?.correct ?? -1) ||
      a.deployment.display.localeCompare(b.deployment.display),
  );
  return (
    <div className="table-wrap">
      <table className="data-table">
        <thead>
          <tr>
            <th>Model</th>
            {kinds.map(([k, title]) => (
              <th key={k}>{title}</th>
            ))}
            {kinds.map(([k, title]) => (
              <th key={k}>{title} p50</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {sorted.map((row) => (
            <tr key={row.key}>
              <ModelCell row={row} />
              {kinds.map(([k]) => (
                <td key={k}>{score(row[k])}</td>
              ))}
              {kinds.map(([k]) => (
                <td key={k}>{fmtMs(row[k]?.p50_ms ?? null)}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function V2Page() {
  const { deployments, runs } = useBoardData();
  const places = useMemo(
    () =>
      PLACES.map((p) => ({ ...p, rows: v2Rows(deployments, runs, p.id) })).filter(
        (p) => p.rows.length > 0,
      ),
    [deployments, runs],
  );
  return (
    <section>
      <header className="page-head">
        <h1>
          Zero-Shot IE &amp; Decision Benchmark <span className="version">Version 2</span>
        </h1>
        <p>
          How well models pick a label, find names and read fields when all they get is a
          description, with no training on the task. Cloud models, a GPU and a laptop are listed
          apart. <Link to="/about">What is tested and how</Link> · <a href="/try/">Try a model</a> ·{" "}
          <Link to="/v1">Version 1 results</Link>
        </p>
        <p>
          The main questions are in English, and one person and one AI model voted on their answers
          blind. Sets checked another way say so. Every model gets the same texts and labels, and no
          prompt is tuned for one model. Most also get the question and a description of each label.
          Rerankers and a few small models take less. The main set is <code>{V2_SUITES.main}</code>.
          The harder set, <code>{V2_SUITES.hard}</code>, uses sarcasm, misleading topics and short
          policies. A pair is two texts that differ by a few words, and it counts only when both
          answers are right. One pair is left out, because its answer needs a rule the models were
          not told.
        </p>
        <p className="muted">
          Small gaps mean little. For example, if one system wins six questions that the other gets
          wrong and loses none, the difference just passes a 5% test. Five is not enough. Rerankers
          score each label description against the text and never see the question sentence.
        </p>
      </header>
      <div className="with-toc">
        <Contents places={places} />
        <div className="toc-body">
          {places.map(({ id, anchor, title, note, rows }) => {
            const choice = rows.filter((r) => r.main || r.hard);
            const languages = rows.filter((r) => r.languages);
            const spoken = rows.filter((r) => r.spoken);
            const spans = rows.filter((r) => r.spans);
            const records = rows.filter((r) => r.records);
            const fields = rows.filter((r) => r.fields);
            const media = rows.filter((r) => MEDIA.some(([k]) => r[k]));
            return (
              <div className="card" key={id}>
                <h2 id={anchor}>{title}</h2>
                <p className="muted">
                  {rows.length} deployments. {note}
                  {choice.some((r) => namesOnly(r.deployment)) &&
                    " * These models read label names only, so they never see the descriptions."}
                </p>
                {id === "hosted" && (
                  <p className="muted">
                    Asking several questions about one text in a single request usually costs less
                    per question and takes about as long.{" "}
                    <a href="https://github.com/umstek/zero-shot-ie-bench/blob/main/docs/research/2026-12-27-batching.md">
                      See the test
                    </a>
                    .
                  </p>
                )}
                <PartHeading place={anchor} part="choices" />
                <p className="muted">
                  The charts cover the{" "}
                  {rows.some((r) => r.hard) ? "main and harder questions" : "main questions"}.
                </p>
                <ChoiceCharts rows={rows} />
                <ChoiceTable rows={choice} hosted={id === "hosted"} />
                {spoken.length > 0 && (
                  <>
                    <PartHeading place={anchor} part="spoken" />
                    <p className="muted">
                      <code>{V2_SUITES.spoken}</code>. One clip in each of nine languages: Spanish,
                      French, Chinese, Vietnamese, Turkish, Ukrainian, Sinhala, Icelandic and Welsh.
                      Each clip gets two questions: which of the nine languages it is, and on which
                      of three days the shop is closed. An AI voice reads the texts. A
                      speech-to-text model checked the clips, and no person has.
                    </p>
                    <SpokenTable rows={spoken} />
                  </>
                )}
                {languages.length > 0 && (
                  <>
                    <PartHeading place={anchor} part="languages" />
                    <p className="muted">
                      <code>{V2_SUITES.languages}</code>. Short texts in Spanish, French, Chinese,
                      Vietnamese, Turkish, Ukrainian, Sinhala, Icelandic and Welsh, with a question
                      in English: which day a shop is closed, or who paid. Two AI models checked
                      every answer, and a person checked two. Rerankers never see the question, so
                      they can only guess.
                    </p>
                    <LanguageTable rows={languages} />
                  </>
                )}
                {spans.length > 0 && (
                  <>
                    <PartHeading place={anchor} part="names" />
                    <p className="muted">
                      <code>{V2_SUITES.spans}</code>. Strict F1 needs the right label and both
                      boundaries.
                      {id === "hosted" &&
                        " Some cloud models answer differently when asked again, so a gap of a question or two means little."}
                      {spans.some((r) => r.spans?.errors) &&
                        " A dash means the model returned names that are not in the text, so it has no score."}
                    </p>
                    <SpanCharts rows={spans} set="spans" />
                    <SpanTable rows={spans} set="spans" />
                  </>
                )}
                {records.length > 0 && (
                  <>
                    <PartHeading place={anchor} part="details" />
                    <p className="muted">
                      <code>{V2_SUITES.records}</code>. Short messages with tracking codes, cities,
                      carriers, dates, times and rooms. Some have nothing to find. One person
                      checked the answers.
                    </p>
                    <SpanCharts rows={records} set="records" />
                    <SpanTable rows={records} set="records" />
                  </>
                )}
                {fields.length > 0 && (
                  <>
                    <PartHeading place={anchor} part="fields" />
                    <p className="muted">
                      <code>{V2_SUITES.fields}</code>. Each short document is asked for its invoice
                      number, due date and total. Some documents leave a field out on purpose.
                    </p>
                    <FieldTable rows={fields} />
                  </>
                )}
                {media.length > 0 && (
                  <>
                    <PartHeading place={anchor} part="media" />
                    <p className="muted">
                      Every file was drawn by code or made by an AI model for this test, so no model
                      can have trained on it. One person answered every question before testing. A
                      dash means there is no score, nearly always because the model does not take
                      that kind of file. Models are sorted by the harder pictures. Each video
                      question has two options, so guessing gets about half right. Eight of the 20
                      clips also need the sound, which Decision 3.0 cannot hear. The easy pictures
                      only show which models can read one. The harder ones need a second step, like
                      following a line, reading a clock or adding up an order.
                    </p>
                    <MediaTable rows={media} />
                  </>
                )}
              </div>
            );
          })}
        </div>
      </div>
    </section>
  );
}
