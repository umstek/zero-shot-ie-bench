// Calibration math for decision runs — the one definition of Brier and ECE
// (docs/methodology.md "Tracks and metrics"). The bench scorer calls it while
// a run is scored and the lake calls it again over the stored records, so a
// run reads the same offline as it did live. Pure math: no I/O.
//
// Formulas (kept here so the board and the tests cite the same definitions):
//
//   Brier score, multiclass sum form (Brier 1950; Murphy 1973 decomposes it
//   into reliability + resolution + uncertainty):
//     BS = Σ_i (p_i − y_i)²
//     summed over the item's option list, p_i = probability the adapter
//     reports for option i (missing keys count as 0), y_i = 1 iff option i
//     is gold. Range [0, 2] for k ≥ 2 options; 0 is perfect. Computed only
//     when the adapter supplies a FULL probability vector — a single
//     chosen-class probability cannot reconstruct the other options.
//
//   Expected Calibration Error (Guo et al. 2017, "On Calibration of Modern
//     Deep Neural Networks", eq. 3, M = 10):
//     ECE = Σ_b (n_b / N) · |acc(b) − conf(b)|
//     over 10 equal-width confidence bins [0,.1) … [.9,1.0] on the
//     probability of the selected answer; acc(b) = mean correctness and
//     conf(b) = mean confidence of the samples in bin b; empty bins
//     contribute 0. Range [0, 1].

export type CalibrationSample = {
  /** confidence = probability of the selected answer, in [0, 1] */
  prob: number;
  correct: boolean;
};

export type ReliabilityBin = {
  lower: number; // inclusive
  upper: number; // exclusive, except the last bin which includes 1.0
  n: number;
  confidence: number | null; // mean prob, null when the bin is empty
  accuracy: number | null; // mean correct, null when the bin is empty
};

/** Equal-width reliability diagram: sample i lands in bin
 *  min(B−1, floor(prob_i · B)) (values outside [0, 1] clamp into range). */
export function reliabilityBins(
  samples: readonly CalibrationSample[],
  bins = 10,
): ReliabilityBin[] {
  const acc = new Array<number>(bins).fill(0);
  const conf = new Array<number>(bins).fill(0);
  const n = new Array<number>(bins).fill(0);
  for (const s of samples) {
    if (!Number.isFinite(s.prob)) continue;
    const idx = Math.min(bins - 1, Math.max(0, Math.floor(s.prob * bins)));
    n[idx] = (n[idx] ?? 0) + 1;
    acc[idx] = (acc[idx] ?? 0) + (s.correct ? 1 : 0);
    conf[idx] = (conf[idx] ?? 0) + Math.min(1, Math.max(0, s.prob));
  }
  const out: ReliabilityBin[] = [];
  for (let b = 0; b < bins; b++) {
    const count = n[b] ?? 0;
    out.push({
      lower: b / bins,
      upper: (b + 1) / bins,
      n: count,
      confidence: count > 0 ? (conf[b] ?? 0) / count : null,
      accuracy: count > 0 ? (acc[b] ?? 0) / count : null,
    });
  }
  return out;
}

/** ECE over 10 equal-width confidence bins (Guo et al. 2017, eq. 3).
 *  Returns null when no sample carries a usable probability. */
export function expectedCalibrationError(
  samples: readonly CalibrationSample[],
  bins = 10,
): number | null {
  const usable = samples.filter((s) => Number.isFinite(s.prob));
  if (usable.length === 0) return null;
  let ece = 0;
  for (const bin of reliabilityBins(usable, bins)) {
    if (bin.n > 0 && bin.accuracy !== null && bin.confidence !== null) {
      ece += (bin.n / usable.length) * Math.abs(bin.accuracy - bin.confidence);
    }
  }
  return ece;
}

/** Brier score of one answer (the sum form above) over `keys`, any order.
 *  `probs` must already be a complete distribution (optionDistribution): a
 *  key it lacks is a probability the provider rounded to 0, not an option
 *  it skipped. */
export function brierScore(
  probs: Record<string, number>,
  gold: unknown,
  keys: readonly string[],
): number {
  let sum = 0;
  for (const key of keys) sum += ((probs[key] ?? 0) - (gold === key ? 1 : 0)) ** 2;
  return sum;
}

/** How far a distribution's mass may sit from 1 before it is rejected.
 *  Providers round their probabilities; three decimals over a handful of
 *  options lands well inside this, while a map that dropped an option lands
 *  far outside it. */
export const DISTRIBUTION_SUM_TOLERANCE = 0.01;

/** `value` read as an option → probability distribution, or null when it is
 *  not one: every value a finite number in [0, 1], every requested option
 *  present, and the mass over those options within DISTRIBUTION_SUM_TOLERANCE
 *  of 1. Without an option list only the range and the total mass can be
 *  checked. A list (the TypeSafe wire's option-aligned probabilities) is
 *  never a distribution here. */
export function optionDistribution(
  value: unknown,
  options: readonly string[] | null | undefined,
): Record<string, number> | null {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return null;
  const out: Record<string, number> = {};
  for (const [label, p] of Object.entries(value)) {
    if (typeof p !== "number" || !Number.isFinite(p) || p < 0 || p > 1) return null;
    out[label] = p;
  }
  const keys = options && options.length > 0 ? options : Object.keys(out);
  if (keys.length === 0) return null;
  let sum = 0;
  for (const key of keys) {
    const p = out[key];
    if (p === undefined) return null; // a requested option the map does not cover
    sum += p;
  }
  return Math.abs(sum - 1) <= DISTRIBUTION_SUM_TOLERANCE ? out : null;
}
