// A relation answer is a set of facts: [first name, kind, second name], in that order.

export type Fact = [head: string, kind: string, tail: string];

const nameOf = (v: unknown): string | null => {
  const said = typeof v === "object" && v !== null ? (v as { text?: unknown }).text : v;
  // some local models put spaces around punctuation when they join words again
  const clean = typeof said === "string" ? said.replace(/\s+/g, " ").trim() : "";
  return clean || null;
};

/** Reads the row shapes of the runners and adapters. Null means the answer is not valid.
 *  Kinds that were not asked for are left out: ReLiK always answers with its own list. */
export function parseFacts(prediction: unknown, kinds: ReadonlySet<string>): Fact[] | null {
  if (!Array.isArray(prediction)) return null;
  const facts = new Map<string, Fact>();
  for (const row of prediction) {
    if (typeof row !== "object" || row === null) return null;
    const r = row as Record<string, unknown>;
    const [first, kind, second] = Array.isArray(row)
      ? row
      : [r.head ?? r.subject, r.relation, r.tail ?? r.object];
    const head = nameOf(first);
    const tail = nameOf(second);
    if (!head || !tail || typeof kind !== "string") return null;
    if (kinds.has(kind)) facts.set(JSON.stringify([head, kind, tail]), [head, kind, tail]);
  }
  return [...facts.values()];
}

/** Right only when every fact is found and nothing is added. */
export function scoreRelation(
  prediction: unknown,
  gold: unknown,
  kinds: readonly string[],
): { correct: boolean; tp: number; fp: number; fn: number } {
  const asked = new Set(kinds);
  const want = parseFacts(gold, asked);
  if (!want || want.length !== (gold as unknown[]).length)
    throw new Error("the expected facts are not valid");
  const got = parseFacts(prediction, asked);
  const keys = new Set(want.map((f) => JSON.stringify(f)));
  const tp = (got ?? []).filter((f) => keys.has(JSON.stringify(f))).length;
  const fp = (got ?? []).length - tp;
  const fn = want.length - tp;
  return { correct: got !== null && !fp && !fn, tp, fp, fn };
}
