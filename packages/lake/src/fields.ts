// Typed field scoring: one point per field. Browser-safe, no filesystem.
// Text and dates must match exactly, numbers by value. Null means "not stated"
// and is right only when the document leaves the field out. The prompt says "empty
// if not stated", so an empty string is read as null.

export type FieldScore = {
  correct: number;
  total: number;
  /** fields the document states, and fields it leaves out */
  present: { correct: number; total: number };
  absent: { correct: number; total: number };
};

const record = (v: unknown): Record<string, unknown> | null =>
  typeof v === "object" && v !== null && !Array.isArray(v) ? (v as Record<string, unknown>) : null;

/** The adapter keeps each answer's evidence; only its `value` is scored.
 *  Undefined (no answer at all) is never right, not even for an absent field. */
function answeredValue(prediction: unknown, field: string): unknown {
  const answer = record(record(prediction)?.[field]);
  if (!answer || !Object.hasOwn(answer, "value")) return undefined;
  return answer.value === "" ? null : answer.value;
}

export function scoreFields(prediction: unknown, gold: unknown): FieldScore {
  const want = record(gold);
  if (!want || Object.keys(want).length === 0) throw new Error("gold is not a field record");
  const score: FieldScore = {
    correct: 0,
    total: 0,
    present: { correct: 0, total: 0 },
    absent: { correct: 0, total: 0 },
  };
  for (const [field, expected] of Object.entries(want)) {
    const right = answeredValue(prediction, field) === expected ? 1 : 0;
    const side = expected === null ? score.absent : score.present;
    side.total += 1;
    side.correct += right;
    score.total += 1;
    score.correct += right;
  }
  return score;
}

export function sumFields(scores: FieldScore[]): FieldScore {
  const add = (pick: (s: FieldScore) => { correct: number; total: number }) => ({
    correct: scores.reduce((n, s) => n + pick(s).correct, 0),
    total: scores.reduce((n, s) => n + pick(s).total, 0),
  });
  return { ...add((s) => s), present: add((s) => s.present), absent: add((s) => s.absent) };
}
