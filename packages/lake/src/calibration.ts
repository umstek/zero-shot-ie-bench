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
