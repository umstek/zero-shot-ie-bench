// Exact-choice scoring — the v0 decision rule: prediction === gold, a plain
// string comparison with no normalization (docs/plan/02: decision primary
// metric is accuracy; secondary Brier + ECE).
//
//   Correctness (v0 rule)
//     correct := (choice === gold)  — exact string compare, untrimmed.
//     A null prediction (no parseable choice, e.g. transport/parse error)
//     is simply incorrect.
//
// The Brier and ECE formulas live with their math in the lake's pure
// calibration subpath, which the lake also runs over the stored records.
import { brierScore, optionDistribution } from "@zsib/lake/calibration";
export type DecisionScored = {
  correct: boolean;
  score: 0 | 1; // 1 = exact match (RunItem.score for this track)
  prob: number | null; // probability of the selected option, when reported
  brier: number | null; // Σ_i (p_i − y_i)² when a full prob vector exists
};

export type DecisionScorerOptions = {
  /** the item's option list (question.options) — bounds the Brier sum */
  options?: readonly string[] | null;
  /** adapter-reported probability of the selected option */
  prob?: number | null;
  /** adapter-reported full option → probability vector */
  probs?: Record<string, number> | null;
};

/** Accept the shapes a run can carry: a bare label string, null, or a
 *  {choice, prob?, probs?} object. The v0 rule never normalizes the label. */
export function normalizeDecisionChoice(
  prediction: unknown,
  opts: DecisionScorerOptions = {},
): { choice: string | null; prob: number | null; probs: Record<string, number> | null } {
  let choice: string | null = null;
  let prob = opts.prob ?? null;
  let probs = opts.probs ?? null;
  if (typeof prediction === "string") {
    choice = prediction;
  } else if (typeof prediction === "object" && prediction !== null) {
    const obj = prediction as { choice?: unknown; prob?: unknown; probs?: unknown };
    if (typeof obj.choice === "string") choice = obj.choice;
    if (prob === null && typeof obj.prob === "number") prob = obj.prob;
    if (probs === null && typeof obj.probs === "object" && obj.probs !== null) {
      probs = obj.probs as Record<string, number>;
    }
  }
  // A probability without a selected option is meaningless for this track.
  return { choice, prob: choice === null ? null : prob, probs };
}

/** Score one decision item. `gold` is the gold label string; the comparison
 *  is `===` exactly as the v0 bench did. */
export function scoreDecision(
  prediction: unknown,
  gold: unknown,
  opts: DecisionScorerOptions = {},
): DecisionScored {
  const { choice, prob, probs } = normalizeDecisionChoice(prediction, opts);
  const correct = choice !== null && choice === gold;

  let brier: number | null = null;
  // only a complete distribution is scored: a map that dropped an option
  // would read that option as probability 0 and understate the error
  const dist = optionDistribution(probs, opts.options);
  if (dist) {
    // Option order: the item's option list when present (keys outside it are
    // ignored), else the sorted prob keys for determinism.
    const keys = opts.options && opts.options.length > 0 ? opts.options : Object.keys(dist).sort();
    brier = brierScore(dist, gold, keys);
  }

  return { correct, score: correct ? 1 : 0, prob, brier };
}
