import type { Question, QuestionSet } from "../types";

// The questions page: a visitor's answers, and where they place among the models.
// Answers stay in the visitor's browser.

export type Span = [start: number, end: number, label: string];
export type Fields = Record<string, string | number | null>;
/** null: the visitor asked for the answer without trying */
export type Answer = string | Span[] | Fields | null;
export type Answers = Record<string, Answer>;

export const keyOf = (set: QuestionSet, q: Question) => `${set.id}/${q.id}`;

const STORE = "zsib:answers";

export function readAnswers(): Answers {
  try {
    const saved: unknown = JSON.parse(localStorage.getItem(STORE) ?? "{}");
    return saved && typeof saved === "object" && !Array.isArray(saved) ? (saved as Answers) : {};
  } catch {
    return {};
  }
}

export function writeAnswers(answers: Answers): void {
  try {
    localStorage.setItem(STORE, JSON.stringify(answers));
  } catch {
    // private windows and full storage: the answers last until the page closes
  }
}

const spanKeys = (spans: Span[]) => spans.map((s) => s.join("/")).sort();

/** The same rule the models get: every name or field in a text must be right. */
export function isRight(q: Question, answer: Answer): boolean {
  if (answer === null) return false;
  if (q.type === "choice") return answer === q.gold;
  if (q.type === "ner-labels")
    return (
      Array.isArray(answer) && spanKeys(answer).join() === spanKeys((q.gold ?? []) as Span[]).join()
    );
  const gold = q.gold as Fields;
  return (
    typeof answer === "object" &&
    !Array.isArray(answer) &&
    Object.entries(gold).every(([name, value]) => (answer[name] ?? null) === value)
  );
}

/** Did the system with this answer string get question `at` right? */
export const systemRight = (q: Question, answers: string, at: number) =>
  q.type === "choice"
    ? answers[at] === String((q.options ?? []).indexOf(String(q.gold)))
    : answers[at] === "1";

export interface Place {
  /** null for the visitor */
  deployment: string | null;
  right: number;
  rank: number;
}

/** The visitor among the systems that were asked every question the visitor answered. */
export function ranking(sets: QuestionSet[], answers: Answers): { total: number; places: Place[] } {
  const answered = sets
    .map((set) => ({
      set,
      at: set.items.flatMap((q, i) => ((answers[keyOf(set, q)] ?? null) === null ? [] : [i])),
    }))
    .filter(({ at }) => at.length > 0);
  const total = answered.reduce((n, { at }) => n + at.length, 0);
  if (total === 0) return { total, places: [] };
  const systems = new Map<string, { right: number; sets: number }>();
  let mine = 0;
  for (const { set, at } of answered) {
    const asked = at.map((i) => [set.items[i] as Question, i] as const);
    mine += asked.filter(([q]) => isRight(q, answers[keyOf(set, q)] ?? null)).length;
    for (const { deployment, answers: given } of set.systems) {
      const old = systems.get(deployment) ?? { right: 0, sets: 0 };
      const right = asked.filter(([q, i]) => systemRight(q, given, i)).length;
      systems.set(deployment, { right: old.right + right, sets: old.sets + 1 });
    }
  }
  const all = [
    { deployment: null as string | null, right: mine },
    ...[...systems]
      .filter(([, s]) => s.sets === answered.length)
      .map(([deployment, s]) => ({ deployment, right: s.right })),
  ].sort((a, b) => b.right - a.right);
  const places = all.map((p) => ({
    ...p,
    rank: 1 + all.filter((other) => other.right > p.right).length,
  }));
  return { total, places };
}

/** Code-point offsets, as the gold answers use, from positions in a JavaScript string. */
export function toSpan(text: string, from: number, to: number, label: string): Span | null {
  let [start, end] = [Math.min(from, to), Math.max(from, to)];
  while (start < end && /\s/.test(text[start] ?? "")) start++;
  while (end > start && /\s/.test(text[end - 1] ?? "")) end--;
  if (start === end) return null;
  const points = (n: number) => Array.from(text.slice(0, n)).length;
  return [points(start), points(end), label];
}
