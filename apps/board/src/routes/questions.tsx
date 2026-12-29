import { Link } from "@tanstack/react-router";
import { useEffect, useMemo, useRef, useState } from "react";
import { FeedbackSection } from "../components/feedback";
import {
  type Answer,
  type Answers,
  type Fields,
  isRight,
  keyOf,
  type Place,
  ranking,
  readAnswers,
  type Span,
  systemRight,
  toSpan,
  writeAnswers,
} from "../lib/quiz";
import { useBoardData, useQuestions } from "../queries/data";
import type { Question, QuestionSet } from "../types";

// Every version 2 question. A visitor can answer, see how the models did on the same
// questions, and challenge an answer in its own comment thread.

const PAGE = 20;
const INPUTS = [
  ["text", "Text"],
  ["image", "Pictures"],
  ["audio", "Sound"],
  ["video", "Video"],
] as const;

const languageNames = new Intl.DisplayNames(["en"], { type: "language" });
const words = (label: string) => label.replaceAll("_", " ");

interface Entry {
  key: string;
  set: QuestionSet;
  q: Question;
  at: number;
  /** share of tested systems that got it right */
  share: number;
}

function Media({ q }: { q: Question }) {
  if (!q.media) return null;
  const { type, url } = q.media;
  if (type === "image")
    return <img className="q-media" src={url} loading="lazy" alt="Shown for this question" />;
  // The files are made for the test. Captions would give the answers away.
  if (type === "audio")
    // biome-ignore lint/a11y/useMediaCaption: captions would give the answer away
    return <audio className="q-media" src={url} controls preload="none" />;
  // biome-ignore lint/a11y/useMediaCaption: captions would give the answer away
  return <video className="q-media" src={url} controls preload="metadata" />;
}

function MarkedText({ text, spans }: { text: string; spans: Span[] }) {
  const chars = Array.from(text);
  const parts: React.ReactNode[] = [];
  let last = 0;
  for (const [start, end, label] of [...spans].sort((a, b) => a[0] - b[0])) {
    parts.push(chars.slice(last, start).join(""));
    parts.push(
      <mark key={start} data-label={words(label)}>
        {chars.slice(start, end).join("")}
      </mark>,
    );
    last = end;
  }
  parts.push(chars.slice(last).join(""));
  return <>{parts}</>;
}

function ChoiceForm({ q, onAnswer }: { q: Question; onAnswer: (a: Answer) => void }) {
  return (
    <div className="q-options">
      {(q.options ?? []).map((option) => (
        <button
          type="button"
          className="btn q-option"
          key={option}
          onClick={() => onAnswer(option)}
        >
          <strong>{words(option)}</strong>
          {q.criteria?.[option] && <span className="muted">{q.criteria[option]}</span>}
        </button>
      ))}
    </div>
  );
}

function NamesForm({ q, onAnswer }: { q: Question; onAnswer: (a: Answer) => void }) {
  const [spans, setSpans] = useState<Span[]>([]);
  const [problem, setProblem] = useState("");
  const box = useRef<HTMLParagraphElement>(null);
  const text = q.text ?? "";

  function mark(label: string) {
    const selection = window.getSelection();
    const range = selection?.rangeCount ? selection.getRangeAt(0) : null;
    if (!range || !box.current?.contains(range.commonAncestorContainer) || range.collapsed)
      return setProblem("First select the words in the text above.");
    const before = document.createRange();
    before.selectNodeContents(box.current);
    before.setEnd(range.startContainer, range.startOffset);
    const from = before.toString().length;
    const span = toSpan(text, from, from + range.toString().length, label);
    if (!span) return setProblem("First select the words in the text above.");
    if (spans.some(([start, end]) => span[0] < end && start < span[1]))
      return setProblem("Part of that is already marked. Clear the marks to change it.");
    selection?.removeAllRanges();
    setProblem("");
    setSpans([...spans, span]);
  }

  return (
    <>
      <p className="q-text" ref={box} dir="auto">
        <MarkedText text={text} spans={spans} />
      </p>
      <p className="muted q-hint">
        Select words in the text, then press what they are. Some texts have nothing to mark.
      </p>
      <div className="q-options">
        {(q.options ?? []).map((label) => (
          <button
            type="button"
            className="btn"
            key={label}
            // keep the selection when the button is pressed
            onPointerDown={(e) => e.preventDefault()}
            onClick={() => mark(label)}
          >
            {words(label)}
          </button>
        ))}
      </div>
      {problem && <p className="feedback-error">{problem}</p>}
      <div className="q-options">
        <button type="button" className="btn btn-primary" onClick={() => onAnswer(spans)}>
          {spans.length ? "Check my marks" : "There is nothing to mark"}
        </button>
        {spans.length > 0 && (
          <button type="button" className="linkish" onClick={() => setSpans([])}>
            Clear the marks
          </button>
        )}
      </div>
    </>
  );
}

function FieldsForm({ q, onAnswer }: { q: Question; onAnswer: (a: Answer) => void }) {
  const fields = Object.entries(q.fields ?? {});
  return (
    <form
      className="q-fields"
      onSubmit={(e) => {
        e.preventDefault();
        const data = new FormData(e.currentTarget);
        const answer: Fields = {};
        for (const [name, { type }] of fields) {
          const value = String(data.get(name) ?? "").trim();
          answer[name] = value === "" ? null : type === "number" ? Number(value) : value;
        }
        onAnswer(answer);
      }}
    >
      {fields.map(([name, { type, instructions }]) => (
        <label className="feedback-field" key={name}>
          <strong>{words(name)}</strong>
          <span className="muted">{instructions}</span>
          <input
            name={name}
            type={type === "text" ? "text" : type}
            step={type === "number" ? "any" : undefined}
            autoComplete="off"
          />
        </label>
      ))}
      <div>
        <button type="submit" className="btn btn-primary">
          Check my answer
        </button>
      </div>
    </form>
  );
}

function shown(q: Question, value: unknown): React.ReactNode {
  if (q.type === "choice") return <strong>{words(String(value))}</strong>;
  if (q.type === "ner-labels") {
    const spans = value as Span[];
    return spans.length ? (
      <span className="q-text">
        <MarkedText text={q.text ?? ""} spans={spans} />
      </span>
    ) : (
      <strong>nothing to mark</strong>
    );
  }
  return (
    <strong>
      {Object.entries(value as Fields)
        .map(([name, v]) => `${words(name)}: ${v ?? "not stated"}`)
        .join(" · ")}
    </strong>
  );
}

function Result({ entry, answer }: { entry: Entry; answer: Answer }) {
  const { q, set, at } = entry;
  const right = isRight(q, answer);
  const total = set.systems.length;
  const picked = (i: number) => set.systems.filter((s) => s.answers[at] === String(i)).length;
  const correct = set.systems.filter((s) => systemRight(q, s.answers, at)).length;
  return (
    <div className="q-result">
      <p className={answer === null ? "" : right ? "q-right" : "q-wrong"} role="status">
        {answer === null ? "Not tried. " : right ? "✓ Right. " : "✗ Not the answer we have. "}
        {!right && <>The answer is {shown(q, q.gold)}</>}
      </p>
      {answer !== null && !right && <p className="muted">You said {shown(q, answer)}</p>}
      <p className="muted">
        {correct} of {total} tested systems got this right.
      </p>
      {q.type === "choice" && (
        <ul className="q-bars">
          {(q.options ?? []).map((option, i) => (
            <li key={option}>
              <span>
                {words(option)}
                {option === q.gold && " ✓"}
              </span>
              <span className="q-bar">
                <span style={{ width: `${(100 * picked(i)) / Math.max(total, 1)}%` }} />
              </span>
              <span className="muted">{picked(i)}</span>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

function QuestionCard({
  entry,
  answer,
  onAnswer,
}: {
  entry: Entry;
  answer: Answer | undefined;
  onAnswer: (key: string, a: Answer | undefined) => void;
}) {
  const { key, set, q } = entry;
  const [challenge, setChallenge] = useState(false);
  const open = answer === undefined;
  const give = (a: Answer) => onAnswer(key, a);
  const ask =
    q.ask ??
    (q.type === "ner-labels" ? "Mark every name or detail of these kinds." : "Fill in the fields.");
  return (
    <article className="card q-card">
      <div className="q-meta muted">
        <span>{set.title}</span>
        {q.lang && q.lang !== "en" && <span>{languageNames.of(q.lang)}</span>}
        <a href={`/questions/?q=${encodeURIComponent(key)}`}>{q.id}</a>
      </div>
      <Media q={q} />
      {q.text && !(open && q.type === "ner-labels") && (
        <p className="q-text" dir="auto">
          {q.text}
        </p>
      )}
      <h2>{ask}</h2>
      {open && q.type === "choice" && <ChoiceForm q={q} onAnswer={give} />}
      {open && q.type === "ner-labels" && <NamesForm q={q} onAnswer={give} />}
      {open && q.type === "typed-extract" && <FieldsForm q={q} onAnswer={give} />}
      {!open && <Result entry={entry} answer={answer} />}
      <div className="q-actions">
        {open ? (
          <button type="button" className="linkish" onClick={() => give(null)}>
            Show the answer without trying
          </button>
        ) : (
          <button type="button" className="linkish" onClick={() => onAnswer(key, undefined)}>
            Answer again
          </button>
        )}
        <button type="button" className="linkish" onClick={() => setChallenge(!challenge)}>
          {challenge ? "Close the discussion" : "Challenge this question"}
        </button>
      </div>
      {challenge && (
        <>
          {open && <p className="muted">Other people’s comments may give the answer away.</p>}
          <FeedbackSection
            topic={`questions/${set.id.split("/")[1]}/${q.id}`}
            title="Challenge this question"
            intro={`Is the answer wrong, or is there a second right one? Say why. No account needed.${set.reviewers ? ` Checked by: ${set.reviewers}.` : ""}`}
            empty="Nobody has challenged this question yet."
            placeholder="What is wrong with it, and what should the answer be?"
          />
        </>
      )}
    </article>
  );
}

function Standing({
  sets,
  answers,
  onReset,
}: {
  sets: QuestionSet[];
  answers: Answers;
  onReset: () => void;
}) {
  const { deployments } = useBoardData();
  const [only, setOnly] = useState("");
  const [all, setAll] = useState(false);
  const byId = useMemo(() => new Map(deployments.map((d) => [d.deployment_id, d])), [deployments]);
  const mine = sets.filter((s) => s.items.some((q) => (answers[keyOf(s, q)] ?? null) !== null));
  const chosen = mine.some((s) => s.id === only) ? only : "";
  const { total, places } = useMemo(
    () => ranking(chosen ? mine.filter((s) => s.id === chosen) : mine, answers),
    [chosen, mine, answers],
  );
  const at = places.findIndex((p) => p.deployment === null);
  const you = places[at];
  const tied = places.filter((p) => p.rank === you?.rank).length - 1;
  if (!you)
    return (
      <div className="card">
        <h2>Your place among the models</h2>
        <p className="muted">
          Answer a question and you will appear here, next to the models that were asked the same
          ones. Your answers stay in this browser.
        </p>
      </div>
    );
  // the top three, and the neighbours above and below
  const near = (p: Place, i: number) => all || i < 3 || Math.abs(i - at) <= 2 || p === you;
  const rows = places.map((p, i) => ({ p, i })).filter(({ p, i }) => near(p, i));
  return (
    <div className="card">
      <h2>Your place among the models</h2>
      <p>
        You got{" "}
        <strong>
          {you.right} of {total}
        </strong>{" "}
        right.{" "}
        {places.length > 1 ? (
          <>
            That is place <strong>{you.rank}</strong> of {places.length}
            {tied > 0 && `, shared with ${tied} ${tied === 1 ? "model" : "models"}`}, on the same
            questions.
          </>
        ) : (
          "No model was asked every kind of question you answered."
        )}
        {mine.length > 1 && !chosen && places.length < 20 && (
          <> Few models were asked all these kinds. Pick one set below to compare with more.</>
        )}
        {total < 10 && " With so few answers, luck matters a lot."}
      </p>
      <div className="q-filters">
        {mine.length > 1 && (
          <label>
            Compare on{" "}
            <select value={chosen} onChange={(e) => setOnly(e.target.value)}>
              <option value="">everything I answered</option>
              {mine.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.title}
                </option>
              ))}
            </select>
          </label>
        )}
        <button type="button" className="linkish" onClick={onReset}>
          Forget my answers
        </button>
      </div>
      <div className="table-wrap">
        <table className="data-table">
          <thead>
            <tr>
              <th>Place</th>
              <th>Model</th>
              <th>Right</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(({ p, i }, n) => {
              const d = p.deployment ? byId.get(p.deployment) : undefined;
              const gap = n > 0 && (rows[n - 1]?.i ?? 0) < i - 1;
              return (
                <tr
                  key={p.deployment ?? "you"}
                  className={`${p.deployment === null ? "q-you" : ""} ${gap ? "q-gap" : ""}`}
                >
                  <td>{p.rank}</td>
                  <td>
                    {p.deployment === null ? (
                      <strong>You</strong>
                    ) : d ? (
                      <Link to="/model/$" params={{ _splat: d.model_id }}>
                        {d.display}
                      </Link>
                    ) : (
                      p.deployment
                    )}
                  </td>
                  <td>
                    {p.right}/{total}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      {places.length > 8 && (
        <button type="button" className="linkish" onClick={() => setAll(!all)}>
          {all ? "Show fewer" : `Show all ${places.length}`}
        </button>
      )}
    </div>
  );
}

const STATES = [
  ["", "Any"],
  ["open", "Not answered"],
  ["right", "I got right"],
  ["wrong", "I got wrong"],
] as const;

export function QuestionsPage() {
  const sets = useQuestions();
  const [answers, setAnswers] = useState<Answers>({});
  const [single, setSingle] = useState("");
  const [input, setInput] = useState("");
  const [setId, setSetId] = useState("");
  const [lang, setLang] = useState("");
  const [state, setState] = useState("");
  const [search, setSearch] = useState("");
  const [hardest, setHardest] = useState(false);
  const [limit, setLimit] = useState(PAGE);
  // answers given while the "not answered" or "wrong" filter is on stay in view
  const [kept, setKept] = useState<Set<string>>(new Set());

  // stored answers and ?q= exist only in the browser, not in the prebuilt page
  useEffect(() => {
    setAnswers(readAnswers());
    setSingle(new URLSearchParams(window.location.search).get("q") ?? "");
  }, []);

  const entries = useMemo(
    () =>
      sets.flatMap((set) =>
        set.items.map((q, at): Entry => {
          const right = set.systems.filter((s) => systemRight(q, s.answers, at)).length;
          const share = right / Math.max(set.systems.length, 1);
          return { key: keyOf(set, q), set, q, at, share };
        }),
      ),
    [sets],
  );
  const languages = useMemo(
    () =>
      [...new Set(entries.flatMap(({ q }) => q.lang ?? []))]
        .map((code) => [code, languageNames.of(code) ?? code] as const)
        .sort((a, b) => a[1].localeCompare(b[1])),
    [entries],
  );

  const known = entries.some((e) => e.key === single);
  const filtered = useMemo(() => {
    if (known) return entries.filter((e) => e.key === single);
    const wanted = search.trim().toLowerCase();
    const list = entries.filter(({ key, set, q }) => {
      if (input && set.input !== input) return false;
      if (setId && set.id !== setId) return false;
      if (lang && q.lang !== lang) return false;
      if (wanted && !`${q.id} ${q.text ?? ""} ${q.ask ?? ""}`.toLowerCase().includes(wanted))
        return false;
      if (!state || kept.has(key)) return true;
      const answer = answers[key];
      if (state === "open") return answer === undefined;
      return answer != null && isRight(q, answer) === (state === "right");
    });
    return hardest ? [...list].sort((a, b) => a.share - b.share) : list;
  }, [entries, known, single, search, input, setId, lang, state, answers, kept, hardest]);

  const save = (next: Answers) => {
    setAnswers(next);
    writeAnswers(next);
  };
  const onAnswer = (key: string, answer: Answer | undefined) => {
    const { [key]: _, ...rest } = answers;
    save(answer === undefined ? rest : { ...rest, [key]: answer });
    setKept((old) => new Set(old).add(key));
  };
  /** Every filter change starts the list again. */
  const pick = (change: () => void) => {
    change();
    setLimit(PAGE);
    setKept(new Set());
  };
  const select = (
    label: string,
    value: string,
    set: (v: string) => void,
    options: readonly (readonly [string, string])[],
  ) => (
    <label>
      {label}{" "}
      <select value={value} onChange={(e) => pick(() => set(e.target.value))}>
        {options.map(([id, name]) => (
          <option key={id} value={id}>
            {name}
          </option>
        ))}
      </select>
    </label>
  );

  return (
    <section>
      <header className="page-head">
        <h1>The questions</h1>
        <p>
          All {entries.length} scored questions of version 2. Answer them yourself, see where you
          would rank among the models, and challenge an answer you disagree with. You see the same
          words the models get.{" "}
          <Link to="/results/$job" params={{ job: "text" }}>
            Model results
          </Link>
        </p>
      </header>
      <Standing
        sets={sets}
        answers={answers}
        onReset={() => {
          if (window.confirm("Forget all your answers?")) save({});
        }}
      />
      {known ? (
        <p>
          One question.{" "}
          <button
            type="button"
            className="linkish"
            onClick={() => {
              setSingle("");
              window.history.replaceState(null, "", "/questions/");
            }}
          >
            Show all questions
          </button>
        </p>
      ) : (
        <>
          <div className="q-filters">
            {select(
              "Input",
              input,
              (v) => {
                setInput(v);
                setSetId("");
              },
              [["", "Any"], ...INPUTS],
            )}
            {select("Set", setId, setSetId, [
              ["", "Any"],
              ...sets
                .filter((s) => !input || s.input === input)
                .map((s) => [s.id, s.title] as const),
            ])}
            {select("Language", lang, setLang, [["", "Any"], ...languages])}
            {select("My answers", state, setState, STATES)}
            {select("Order", hardest ? "hard" : "", (v) => setHardest(v === "hard"), [
              ["", "By set"],
              ["hard", "Hardest for models first"],
            ])}
            <label>
              Search{" "}
              <input
                type="search"
                value={search}
                onChange={(e) => pick(() => setSearch(e.target.value))}
              />
            </label>
          </div>
          <p className="muted table-status">
            {filtered.length} {filtered.length === 1 ? "question" : "questions"}
          </p>
        </>
      )}
      {filtered.slice(0, limit).map((entry) => (
        <QuestionCard
          key={entry.key}
          entry={entry}
          answer={answers[entry.key]}
          onAnswer={onAnswer}
        />
      ))}
      {filtered.length > limit && (
        <button type="button" className="btn" onClick={() => setLimit(limit + PAGE)}>
          Show {Math.min(PAGE, filtered.length - limit)} more
        </button>
      )}
    </section>
  );
}
