import { Link, useNavigate } from "@tanstack/react-router";
import { useMemo } from "react";
import { PlaceSwitch, placeTitle, usePageSearch, useRows } from "../components/place-switch";
import { Term } from "../components/term";
import { fmtMs, fmtUsdCompact } from "../lib/format";
import {
  type By,
  type Entry,
  hosting,
  JOBS,
  type Job,
  type JobId,
  PLACES,
  type PlaceId,
  pick,
  type Row,
  ranked,
  type Standing,
  shortName,
  standing,
} from "../lib/jobs";

// The front page: who is best at what, by how much, and which model to take.

const ICONS: Record<JobId, string> = {
  text: "M4 5h16M4 10h16M4 15h10M4 20h7",
  languages: "M12 3a9 9 0 1 0 0 18a9 9 0 1 0 0-18M3 12h18M12 3c-5 5-5 13 0 18M12 3c5 5 5 13 0 18",
  pictures: "M4 5h16v14H4zM4 16l5-5 4 4 3-3 4 4M15 9h.01",
  sound: "M4 10v4M8 7v10M12 4v16M16 8v8M20 10v4",
  video: "M3 6h12v12H3zM15 10l6-3v10l-6-3",
  names: "M12 4a4 4 0 1 0 0 8a4 4 0 1 0 0-8M4 21c1-9 15-9 16 0",
  details: "M3 7h11v10H3zM14 10h4l3 3v4h-7M7 17v2M17 17v2",
  fields: "M6 3h12v18l-3-2-3 2-3-2-3 2zM9 8h6M9 12h6",
};

const LEADS: Record<Standing["lead"], string> = {
  tie: "Tie",
  small: "Small lead",
  clear: "Clear lead",
  alone: "Only one tested",
};

const nameOf = (e: Entry) => shortName(e.row.deployment.display);
const plural = (n: number, one: string, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;
const dollars = (per1k: number) => fmtUsdCompact(per1k / 1000);

/** The price of a million questions, from the price of a thousand. */
const million = (per1k: number) =>
  per1k < 0.001 ? "less than $1" : `about $${Math.round(per1k * 1000).toLocaleString("en")}`;

function Bar({ entry, others, first }: { entry: Entry; others: number; first?: boolean }) {
  return (
    <div className="bar-row">
      <div className="bar-label">
        <span>
          {nameOf(entry)}
          {others > 0 && <span className="muted"> +{others} more</span>}
        </span>
        <span>{entry.score.text}</span>
      </div>
      <div className="bar-track">
        <div
          className={first ? "bar-fill bar-first" : "bar-fill"}
          style={{ width: `${entry.score.value * 100}%` }}
        />
      </div>
    </div>
  );
}

/** "1 more right answer than Jev 1.16", in the unit of the job. */
function leadText(job: Job, { top, next, lead }: Standing): string {
  const [best, second] = [top[0], next[0]];
  if (!best) return "";
  if (lead === "tie") {
    const cheap = [...top].filter((e) => e.price != null);
    cheap.sort((a, b) => (a.price ?? 0) - (b.price ?? 0));
    const cheapest = cheap[0];
    return cheapest && cheapest !== best
      ? `Fastest: ${nameOf(best)}. Cheapest: ${nameOf(cheapest)}.`
      : `Fastest: ${nameOf(best)}.`;
  }
  if (!second) return "No other model could be compared here.";
  const than = nameOf(second);
  if (job.measure === "strict F1") {
    const points = ((best.score.value - second.score.value) * 100).toFixed(1);
    return `${points} points ahead of ${than}`;
  }
  const more = best.score.right - second.score.right;
  const unit = job.id === "fields" ? "right field" : "right answer";
  return `${more} more ${more === 1 ? unit : `${unit}s`} than ${than}`;
}

function JobCard({ job, rows, at }: { job: Job; rows: Row[]; at: PlaceId }) {
  const entries = ranked(
    rows.filter((r) => r.at === at),
    job,
  );
  const s = standing(entries);
  const best = s?.top[0];
  return (
    <Link to="/results/$job" params={{ job: job.id }} search={{ at }} className="job-card">
      <span className="job-head">
        <svg viewBox="0 0 24 24" aria-hidden="true">
          <path d={ICONS[job.id]} />
        </svg>
        <span>{job.short}</span>
        {s && <span className={`lead lead-${s.lead}`}>{LEADS[s.lead]}</span>}
      </span>
      {s && best ? (
        <>
          <strong className="job-winner">
            {s.lead === "tie" ? `${s.top.length}-way tie` : nameOf(best)}
          </strong>
          <span className="job-lead">{leadText(job, s)}</span>
          <Bar entry={best} others={s.top.length - 1} first />
          {s.next[0] && <Bar entry={s.next[0]} others={s.next.length - 1} />}
          <span className="job-more">
            {plural(entries.length, "model")} compared · See {entries.length === 1 ? "it" : "all"} →
          </span>
        </>
      ) : (
        <span className="muted">No model that runs here has a result for this job.</span>
      )}
    </Link>
  );
}

const BY: { id: By; title: string }[] = [
  { id: "right", title: "Right answers" },
  { id: "speed", title: "Speed" },
  { id: "price", title: "Low price" },
];

function Choice<T extends string>({
  label,
  value,
  options,
  onChange,
}: {
  label: string;
  value: T;
  options: readonly { id: T; title: string }[];
  onChange: (value: T) => void;
}) {
  return (
    <label className="choice">
      <span>{label}</span>
      <select value={value} onChange={(e) => onChange(e.target.value as T)}>
        {options.map((o) => (
          <option key={o.id} value={o.id}>
            {o.title}
          </option>
        ))}
      </select>
    </label>
  );
}

const WHERE = [
  { id: "any", title: "Anywhere" },
  { id: "cloud", title: "In the cloud" },
  { id: "gpu", title: "On my own GPU" },
  { id: "laptop", title: "On a laptop, no GPU" },
] as const;
type Where = (typeof WHERE)[number]["id"];

/** Why this model is in the list, in a few words. */
function reason(entries: Entry[], entry: Entry, by: By): string {
  const best = entries[0]?.score;
  if (by === "speed") return "Fast, with at least 90% of the best score.";
  if (by === "price") return "Cheap, with at least 90% of the best score.";
  if (best && entry.score.value === best.value) return "Best score.";
  const behind = (best?.right ?? 0) - entry.score.right;
  return behind > 0 ? `${behind} right behind the best.` : "Just behind the best score.";
}

function Finder({ rows, job, where, by }: { rows: Row[]; job: Job; where: Where; by: By }) {
  const navigate = useNavigate();
  const set = (change: Record<string, string>) =>
    navigate({
      to: "/",
      search: (old: Record<string, unknown>) => ({ ...old, ...change }),
      hash: "find",
      replace: true,
      resetScroll: false,
      hashScrollIntoView: false,
    });
  const entries = ranked(
    rows.filter((r) => where === "any" || r.at === where),
    job,
  );
  const picks = pick(entries, by);
  return (
    <div className="card" id="find">
      <h2>Find a model</h2>
      <div className="choices">
        <Choice
          label="What is the job?"
          value={job.id}
          options={JOBS}
          onChange={(v: JobId) => set({ job: v })}
        />
        <Choice
          label="Where can it run?"
          value={where}
          options={WHERE}
          onChange={(v: Where) => set({ where: v })}
        />
        <Choice
          label="What matters most?"
          value={by}
          options={BY}
          onChange={(v: By) => set({ by: v })}
        />
      </div>
      {picks.length > 0 ? (
        <ol className="picks">
          {picks.map((e) => (
            <li key={e.row.key}>
              <Link to="/model/$" params={{ _splat: e.row.deployment.model_id }}>
                {nameOf(e)}
              </Link>
              <span className="pick-facts">
                {e.score.text} · {fmtMs(e.time)}
                {e.price != null && ` · ${dollars(e.price)} per 1,000`}
                {where === "any" && ` · ${placeTitle(e.row.at)}`}
              </span>
              <span className="muted">{reason(entries, e, by)}</span>
            </li>
          ))}
        </ol>
      ) : (
        <p className="muted">
          {by === "price" && entries.length > 0
            ? "We have no price per question for these. On your own machine you pay for the machine, not per question."
            : "No model that runs there has a result for this job."}
        </p>
      )}
      <p className="muted small">
        Two models with nearly the same score are equally good here: the question sets are small.
        {where === "any" && " Times from different places are not measured the same way."}
      </p>
    </div>
  );
}

const VERDICTS = {
  yes: "Yes, good enough.",
  close: "Close, but the cloud is clearly ahead.",
  "maybe-not": "Probably not, but the set is too small to be sure.",
  no: "No, the cloud is clearly better.",
  none: "We can’t say: no self-hosted model has a result for this job.",
} as const;

const gapText = (cloud: Entry, own: Entry) => {
  const behind = cloud.score.right - own.score.right;
  return behind > 0
    ? `The best self-hosted model has ${behind} fewer right than the best cloud model. That can be luck.`
    : "The best self-hosted model does as well as the best cloud model.";
};

function HostingBox({ rows, job }: { rows: Row[]; job: Job }) {
  const { verdict, cloud, own, laptop, cheapest } = hosting(rows, job);
  const gpuHours = own?.row.at === "gpu" && own.time ? (own.time * 1e6) / 3_600_000 : null;
  return (
    <div className="card" id="self-host">
      <h2>
        Is <Term word="selfHost">self-hosting</Term> good enough?
      </h2>
      <p className="verdict">
        <span className="muted">{job.title}:</span> <strong>{VERDICTS[verdict]}</strong>
        {verdict === "yes" && cloud && own && <span> {gapText(cloud, own)}</span>}
      </p>
      <div className="versus">
        {[
          { title: "Best in the cloud", e: cloud },
          { title: "Best self-hosted", e: own },
          { title: "Fastest good one on a laptop", e: laptop },
        ].map(({ title, e }) => (
          <div key={title}>
            <span className="muted">{title}</span>
            {e ? (
              <>
                <strong>{nameOf(e)}</strong>
                <span>
                  {e.score.text} · {fmtMs(e.time)}
                  {e === own && ` · ${placeTitle(e.row.at)}`}
                </span>
              </>
            ) : (
              <strong>None</strong>
            )}
          </div>
        ))}
      </div>
      <ul className="plain">
        {cheapest?.price != null && (
          <li>
            <strong>Money:</strong> a million questions cost {million(cheapest.price)} with{" "}
            {nameOf(cheapest)} in the cloud
            {gpuHours != null &&
              `, or about ${Math.max(1, Math.round(gpuHours)).toLocaleString("en")} hours of GPU time with ${own ? nameOf(own) : ""}, one question at a time`}
            . Compare that with the price of your GPU.
          </li>
        )}
        <li>
          <strong>Good reasons to self-host:</strong> your text stays with you, it works offline,
          and no provider can change or remove the model.
        </li>
        <li>
          <strong>Not tested:</strong> many questions at the same time, and what a GPU costs to run.
        </li>
      </ul>
    </div>
  );
}

const oneOf = <T extends string>(value: string | undefined, options: readonly { id: T }[], or: T) =>
  options.find((o) => o.id === value)?.id ?? or;

export function HomePage() {
  const rows = useRows();
  const search = usePageSearch();
  const at = oneOf<PlaceId>(search.at, PLACES, "cloud");
  const job = JOBS.find((j) => j.id === search.job) ?? JOBS[0];
  const where = oneOf<Where>(search.where, WHERE, "any");
  const by = oneOf<By>(search.by, BY, "right");
  const models = useMemo(() => new Set(rows.map((r) => r.deployment.model_id)).size, [rows]);
  return (
    <section>
      <header className="page-head hero">
        <h1>
          Which AI model should you use? <span className="version">Version 2</span>
        </h1>
        <p>
          We asked {models} models the same questions, with no training on the task (
          <Term word="zero-shot">zero-shot</Term>): pick a label, find names, read fields, and
          understand pictures, sound and video. Here is who is best at what, and by how much.
        </p>
        <p className="hero-links">
          <a href="#find" className="btn btn-primary">
            Find a model
          </a>
          <Link to="/results/$job" params={{ job: "text" }} className="btn">
            All results
          </Link>
          <Link to="/questions" className="btn">
            Answer the questions yourself
          </Link>
        </p>
      </header>
      <div className="glance-head">
        <h2>Who is best at what</h2>
        <PlaceSwitch at={at} />
      </div>
      <div className="job-grid">
        {JOBS.map((j) => (
          <JobCard key={j.id} job={j} rows={rows} at={at} />
        ))}
      </div>
      <p className="muted small">
        A <Term word="lead">clear lead</Term> is rare: most sets are small, so one or two more right
        answers can be luck. Pictures are ranked by the harder set. Models that are no longer
        offered are left out here, but stay in the results. Underlined words have an explanation.
      </p>
      <Finder rows={rows} job={job} where={where} by={by} />
      <HostingBox rows={rows} job={job} />
    </section>
  );
}
