import { Link, useParams } from "@tanstack/react-router";
import { type ReactNode, useMemo, useState } from "react";
import { EChart } from "../charts/echart";
import { type ComparePoint, jobPoints, v2ScatterOption } from "../charts/options";
import { type Column, DataTable } from "../components/data-table";
import { PlaceSwitch, placeTitle, usePageSearch, useRows } from "../components/place-switch";
import { Term } from "../components/term";
import { measuredPerItem } from "../lib/cost";
import { fmtDate, fmtMs, fmtPct, fmtUsdCompact, platformOf } from "../lib/format";
import {
  type At,
  JOBS,
  type Job,
  type JobId,
  PLACES,
  type Row,
  ranked,
  shortName,
} from "../lib/jobs";
import { namesOnly, V2_SUITES } from "../lib/v2";
import type { WordId } from "../lib/words";
import type { NerMetrics, Run } from "../types";

// Every version 2 result, one job at a time.

const text = (run?: Run) =>
  run
    ? `${run.correct}/${run.items}${run.errors ? ` · ${run.errors} failed or refused` : ""}`
    : "—";

const share = (run?: Run) => (run ? (run.correct ?? 0) / run.items : null);

const answers = (
  id: string,
  label: string,
  word: WordId,
  of: (r: Row) => Run | undefined,
): Column<Row> => ({ id, label, word, value: (r) => share(of(r)), show: (r) => text(of(r)) });

const portion = (
  id: string,
  label: string,
  word: WordId,
  of: (r: Row) => { correct: number; total: number } | undefined,
): Column<Row> => ({
  id,
  label,
  word,
  value: (r) => {
    const n = of(r);
    return n ? n.correct / n.total : null;
  },
  show: (r) => {
    const n = of(r);
    return n ? `${n.correct}/${n.total}` : "—";
  },
});

type Scored = Extract<NerMetrics, { status: "scored" }>;
const f1 = (
  id: string,
  label: string,
  word: WordId,
  of: (r: Row) => Run | undefined,
  read: (ner: Scored) => number | null,
): Column<Row> => {
  const value = (r: Row) => {
    const ner = of(r)?.ner;
    return ner?.status === "scored" ? read(ner) : null;
  };
  return { id, label, word, value, show: (r) => fmtPct(value(r)) };
};

const spanColumns = (of: (r: Row) => Run | undefined): Column<Row>[] => [
  f1("score", "Strict F1", "f1", of, (n) => n.strict.f1),
  f1("precision", "Precision", "precision", of, (n) => n.strict.precision),
  f1("recall", "Recall", "recall", of, (n) => n.strict.recall),
  f1("overlap", "Partial F1", "overlap", of, (n) => n.overlap.f1),
  answers("whole", "Whole texts right", "whole", of),
];

interface View {
  /** speed and price come from this run */
  run: (r: Row) => Run | undefined;
  columns: Column<Row>[];
  about: ReactNode;
  /** what a reader must know to read the table right */
  notes: string[];
}

const VIEWS: Record<JobId, View> = {
  text: {
    run: (r) => r.main ?? r.hard,
    columns: [
      {
        id: "score",
        label: "All right answers",
        word: "right",
        value: (r) => JOBS[0].score(r)?.value ?? null,
        show: (r) => {
          const s = JOBS[0].score(r);
          return s ? `${s.right}/${s.of}` : "—";
        },
      },
      answers("main", "Main", "main", (r) => r.main),
      answers("harder", "Harder", "harder", (r) => r.hard),
      portion("pairs", "Pairs", "pairs", (r) => r.pairs?.pairs),
    ],
    notes: [
      "A pair counts only when both of its answers are right.",
      "Rerankers never see the question, only the text and the label descriptions.",
    ],
    about: (
      <>
        <p>
          The questions are in English, and one person and one AI model voted on the answers blind.
          Every model gets the same texts and labels, and no prompt is tuned for one model. Most
          also get the question and a description of each label. <Term word="reranker" />s and a few
          small models take less.
        </p>
        <p>
          The main set is <code>{V2_SUITES.main}</code>, the harder one{" "}
          <code>{V2_SUITES.hard}</code>, and the pairs <code>{V2_SUITES.pairs}</code>. One pair is
          left out, because its answer needs a rule the models were not told.
        </p>
      </>
    ),
  },
  languages: {
    run: (r) => r.languages,
    columns: [portion("score", "Right answers", "right", (r) => r.languages?.languages?.read)],
    notes: ["Rerankers never see the question, so here they can only guess."],
    about: (
      <p>
        <code>{V2_SUITES.languages}</code>. Short texts in Spanish, French, Chinese, Vietnamese,
        Turkish, Ukrainian, Sinhala, Icelandic and Welsh, with a question in English: which day a
        shop is closed, or who paid. Two AI models checked every answer, and a person checked two.
        Rerankers never see the question, so they can only guess.
      </p>
    ),
  },
  pictures: {
    run: (r) => r.imageHard ?? r.image,
    columns: [
      answers("score", "Harder pictures", "hardPictures", (r) => r.imageHard),
      answers("easy", "Easy pictures", "easyPictures", (r) => r.image),
    ],
    notes: [
      "The easy pictures only show which models can read one. The ranking uses the harder ones.",
      "A dash means there is no score, nearly always because the model does not take that kind of file.",
    ],
    about: (
      <p>
        <code>{V2_SUITES.imageHard}</code> and <code>{V2_SUITES.image}</code>. Every picture was
        drawn by code or made by an AI model for this test, so no model can have trained on it. One
        person answered every question before testing. The easy pictures only show which models can
        read one.
      </p>
    ),
  },
  sound: {
    run: (r) => r.audio ?? r.spoken,
    columns: [
      answers("score", "Right answers", "right", (r) => r.audio),
      portion("which", "Which language", "which", (r) => r.spoken?.languages?.which),
      portion("says", "What it says", "says", (r) => r.spoken?.languages?.read),
    ],
    notes: [
      "“Which language” and “What it says” are a separate set of nine clips, read by an AI voice. No person has checked them. The ranking does not use them.",
      "A dash means there is no score, nearly always because the model does not take that kind of file.",
    ],
    about: (
      <>
        <p>
          <code>{V2_SUITES.audio}</code>. Every sound was made by code or an AI model for this test.
          One person answered every question before testing.
        </p>
        <p>
          <code>{V2_SUITES.spoken}</code> is the two language columns: one clip in each of nine
          languages, asked which language it is, and on which of three days the shop is closed. An
          AI voice reads the texts. A speech-to-text model checked the clips, and no person has.
        </p>
      </>
    ),
  },
  video: {
    run: (r) => r.video,
    columns: [answers("score", "Right answers", "right", (r) => r.video)],
    notes: [
      "Each question has two options, so guessing gets about half right.",
      "Eight of the 20 clips also need the sound, which Decision 3.0 cannot hear.",
    ],
    about: (
      <p>
        <code>{V2_SUITES.video}</code>. Each question has two options, so guessing gets about half
        right. Every clip was drawn by code or made by an AI model for this test, so no model can
        have trained on it. One person answered every question before testing.
      </p>
    ),
  },
  names: {
    run: (r) => r.spans,
    columns: spanColumns((r) => r.spans),
    notes: [
      "A dash in the scores means the model returned names that are not in the text, so it has no score.",
      "Some cloud models answer differently when asked again.",
    ],
    about: (
      <p>
        <code>{V2_SUITES.spans}</code>. One person and one AI model checked the answers blind. Some
        cloud models answer differently when asked again. A dash means the model returned names that
        are not in the text, so it has no score.
      </p>
    ),
  },
  details: {
    run: (r) => r.records,
    columns: spanColumns((r) => r.records),
    notes: [
      "A dash in the scores means the model returned names that are not in the text, so it has no score.",
      "Some texts have nothing to find, and the right answer is then to find nothing.",
    ],
    about: (
      <p>
        <code>{V2_SUITES.records}</code>. Short messages with tracking codes, cities, carriers,
        dates, times and rooms. Some have nothing to find. One person checked the answers.
      </p>
    ),
  },
  fields: {
    run: (r) => r.fields,
    columns: [
      portion("score", "Fields right", "fields", (r) => r.fields?.fields),
      portion("stated", "Stated fields", "stated", (r) => r.fields?.fields?.present),
      portion("absent", "Missing fields left empty", "absent", (r) => r.fields?.fields?.absent),
      answers("whole", "Whole texts right", "whole", (r) => r.fields),
    ],
    notes: [
      "Some documents leave a field out on purpose, and the right answer is then to leave it empty.",
      "This set has only eight short documents.",
    ],
    about: (
      <p>
        <code>{V2_SUITES.fields}</code>. Each short document is asked for its invoice number, due
        date and total. Some documents leave a field out on purpose.
      </p>
    ),
  },
};

/** GB the model needs at the place where it ran */
const memory = (r: Row) => {
  const needs = r.deployment.requires;
  // the catalog says 0 graphics memory for a model that can also run without a GPU
  return (r.at === "gpu" ? needs?.vram_gb : needs?.ram_gb) || null;
};

function columnsFor(view: View, at: At): Column<Row>[] {
  const time = (id: "p50_ms" | "p95_ms") => (r: Row) => view.run(r)?.[id] ?? null;
  const price = (r: Row) => {
    const run = view.run(r);
    return r.at === "cloud" && run ? measuredPerItem(run) : null;
  };
  return [
    {
      id: "model",
      label: "Model",
      value: (r) => shortName(r.deployment.display).toLowerCase(),
      show: (r) => (
        <>
          <Link to="/model/$" params={{ _splat: r.deployment.model_id }}>
            {shortName(r.deployment.display)}
          </Link>
          {namesOnly(r.deployment) && " *"}
          {r.deployment.status !== "active" && <span className="gone">no longer offered</span>}
        </>
      ),
    },
    ...(at === "all"
      ? [
          {
            id: "where",
            label: "Where",
            word: "where",
            value: (r) => placeTitle(r.at),
            show: (r) => placeTitle(r.at),
          } satisfies Column<Row>,
        ]
      : []),
    ...view.columns,
    {
      id: "time",
      label: "Typical time",
      word: "typical",
      low: true,
      value: time("p50_ms"),
      show: (r) => fmtMs(time("p50_ms")(r)),
    },
    {
      id: "slow",
      label: "Slow time",
      word: "slow",
      low: true,
      value: time("p95_ms"),
      show: (r) => fmtMs(time("p95_ms")(r)),
    },
    ...(at === "cloud" || at === "all"
      ? [
          {
            id: "price",
            label: "Price per 1,000",
            word: "price",
            low: true,
            value: price,
            show: (r) => {
              const each = price(r);
              return each == null ? "—" : fmtUsdCompact(each);
            },
          } satisfies Column<Row>,
        ]
      : []),
    ...(at !== "cloud"
      ? [
          {
            id: "memory",
            label: "Memory needed",
            word: "memory",
            low: true,
            value: memory,
            show: (r) => {
              const gb = memory(r);
              return gb == null ? "—" : `${gb} GB`;
            },
          } satisfies Column<Row>,
        ]
      : []),
    {
      id: "provider",
      label: "Provider or program",
      word: "provider",
      value: (r) => platformOf(r.deployment),
      show: (r) => platformOf(r.deployment),
    },
    {
      id: "date",
      label: "Run date",
      word: "date",
      value: (r) => view.run(r)?.started_at.slice(0, 10) ?? null,
      show: (r) => {
        const run = view.run(r);
        return run ? fmtDate(run.started_at) : "—";
      },
    },
  ];
}

/** Speed, and for the cloud price, against the score of the job. */
function Tradeoffs({ points, measure }: { points: ComparePoint[]; measure: string }) {
  const { speed, price } = useMemo(() => {
    const charged = points.filter((p) => p.perItem);
    return {
      speed: v2ScatterOption(points, "speed", measure),
      price: charged.length > 2 ? v2ScatterOption(charged, "price", measure) : null,
    };
  }, [points, measure]);
  if (points.length < 3) return null;
  return (
    <div className="card">
      <h2>Speed and {measure}</h2>
      <p className="muted">
        Up and to the left is better. The dashed line joins the{" "}
        <Term word="tradeoff">best trade-offs</Term>. The scale on the left may not start at zero.
        Hover a point for its name.
      </p>
      <EChart option={speed} height={380} />
      {price && (
        <>
          <h2 className="second">Price and {measure}</h2>
          <p className="muted">Only models with a measured charge.</p>
          <EChart option={price} height={380} />
        </>
      )}
    </div>
  );
}

/** The caveats of a table, always in view below it. */
function Notes({ job, at, rows }: { job: Job; at: At; rows: Row[] }) {
  return (
    <div className="notes">
      <h3>Good to know</h3>
      <ul className="plain">
        <li>
          Small gaps mean little. If one model wins six questions that another gets wrong and loses
          none, the difference just passes a 5% test. Five is not enough.
        </li>
        {VIEWS[job.id].notes.map((note) => (
          <li key={note}>{note}</li>
        ))}
        {rows.some((r) => namesOnly(r.deployment)) && (
          <li>* These models read label names only, never the descriptions.</li>
        )}
        {at === "cloud" && <li>Times include the network trip and any wait at the provider.</li>}
        {at === "gpu" && (
          <li>Every model ran alone on the same NVIDIA L4. Times are the model’s own.</li>
        )}
        {at === "laptop" && <li>Every model ran alone on the same laptop, without a GPU.</li>}
        {at === "all" && (
          <li>
            Cloud times include the network trip and local times do not, so compare them with care.
          </li>
        )}
        {at !== "cloud" && (
          <li>
            The same model can differ by a question or two between GPU and laptop. When it is almost
            50/50 between two answers, tiny rounding differences can change its choice.
          </li>
        )}
      </ul>
    </div>
  );
}

const SIZES = [2, 4, 8, 16, 24];

export function ResultsPage() {
  const rows = useRows();
  const { job: asked } = useParams({ strict: false });
  const search = usePageSearch();
  const job = JOBS.find((j) => j.id === asked) ?? JOBS[0];
  const at: At =
    search.at === "all" ? "all" : (PLACES.find((p) => p.id === search.at)?.id ?? "cloud");
  const view = VIEWS[job.id];

  const [query, setQuery] = useState("");
  const [open, setOpen] = useState(false);
  const [zdr, setZdr] = useState(false);
  const [size, setSize] = useState(0);

  const tested = useMemo(() => {
    const time = (r: Row) => VIEWS[job.id].run(r)?.p50_ms ?? Number.POSITIVE_INFINITY;
    // equal scores keep this order: the fastest first, as on the overview
    return rows
      .filter((r) => job.has(r) && (at === "all" || r.at === at))
      .sort((a, b) => time(a) - time(b));
  }, [rows, job, at]);
  const shown = useMemo(() => {
    const wanted = query.trim().toLowerCase();
    return tested.filter((r) => {
      const d = r.deployment;
      if (open && !d.open_weights) return false;
      // your own machine keeps your data with you, whatever the model
      if (zdr && r.at === "cloud" && d.zdr_safe !== true) return false;
      const gb = memory(r);
      if (size && at !== "cloud" && (r.at === "cloud" || gb == null || gb > size)) return false;
      return `${d.display} ${d.model_id} ${d.org} ${d.license ?? ""} ${platformOf(d)}`
        .toLowerCase()
        .includes(wanted);
    });
  }, [tested, query, open, zdr, size, at]);
  const columns = useMemo(() => columnsFor(view, at), [view, at]);
  const points = useMemo(
    () => (at === "all" ? [] : jobPoints(ranked(tested, job))),
    [tested, job, at],
  );

  return (
    <section>
      <header className="page-head">
        <h1>
          {job.headline} <span className="version">Version 2</span>
        </h1>
        <p>
          Choose a job, then where the model runs. Click a column title to sort. Hover or tap an
          underlined word to see what it means.
        </p>
      </header>
      <div className="with-toc">
        <nav className="toc" aria-label="Jobs">
          <strong>Jobs</strong>
          <ul>
            {JOBS.map((j) => (
              <li key={j.id}>
                <Link
                  to="/results/$job"
                  params={{ job: j.id }}
                  search={{ at }}
                  resetScroll={false}
                  activeProps={{ className: "" }}
                  className={j.id === job.id ? "on" : undefined}
                  aria-current={j.id === job.id ? "page" : undefined}
                >
                  {j.short}
                </Link>
              </li>
            ))}
          </ul>
        </nav>
        <div className="toc-body">
          <div className="card">
            <div className="glance-head">
              <h2>{job.title}</h2>
              <PlaceSwitch at={at} all />
            </div>
            <p className="muted">{job.hint}</p>
            <div className="choices">
              <label className="choice">
                <span>Search</span>
                <input
                  type="search"
                  value={query}
                  placeholder="Model, company or licence"
                  onChange={(e) => setQuery(e.target.value)}
                />
              </label>
              {at !== "cloud" && (
                <label className="choice">
                  <span>Fits in memory of</span>
                  <select value={size} onChange={(e) => setSize(Number(e.target.value))}>
                    <option value={0}>Any size</option>
                    {SIZES.map((gb) => (
                      <option key={gb} value={gb}>
                        {gb} GB
                      </option>
                    ))}
                  </select>
                </label>
              )}
              {(at === "cloud" || at === "all") && (
                <>
                  <span className="check">
                    <input
                      id="open"
                      type="checkbox"
                      checked={open}
                      onChange={(e) => setOpen(e.target.checked)}
                    />
                    <label htmlFor="open">Open weights</label>
                    <Term word="openWeights">?</Term>
                  </span>
                  <span className="check">
                    <input
                      id="zdr"
                      type="checkbox"
                      checked={zdr}
                      onChange={(e) => setZdr(e.target.checked)}
                    />
                    <label htmlFor="zdr">No data kept</label>
                    <Term word="zdr">?</Term>
                  </span>
                </>
              )}
            </div>
            {tested.length > 0 ? (
              <DataTable
                key={`${job.id}/${at}`}
                rows={shown}
                columns={columns}
                start={{ id: "score", down: true }}
                keyOf={(r) => `${r.at}/${r.key}`}
                caption={`${job.title}: ${placeTitle(at)}`}
              />
            ) : (
              <p>No model that runs here has a result for this job. Try another place.</p>
            )}
            <Notes job={job} at={at} rows={tested} />
            <details>
              <summary>How this was tested</summary>
              {view.about}
              {at === "cloud" && (
                <p>
                  Asking several questions about one text in a single request usually costs less per
                  question and takes about as long.{" "}
                  <a href="https://github.com/umstek/zero-shot-ie-bench/blob/main/docs/research/2026-12-27-batching.md">
                    See the test
                  </a>
                  .
                </p>
              )}
            </details>
          </div>
          <Tradeoffs points={points} measure={job.measure} />
        </div>
      </div>
    </section>
  );
}
