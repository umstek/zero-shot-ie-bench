import { describe, expect, test } from "bun:test";
import {
  brierScore,
  expectedCalibrationError,
  optionDistribution,
  reliabilityBins,
} from "../src/calibration.ts";

describe("optionDistribution", () => {
  const options = ["positive", "negative", "neutral"];

  test("accepts a complete, normalized map and forgives rounding", () => {
    const map = { positive: 0.996, negative: 0.002, neutral: 0.002 };
    expect(optionDistribution(map, options)).toEqual(map);
    // three decimals over three options
    expect(
      optionDistribution({ positive: 0.999, negative: 0, neutral: 0 }, options),
    ).not.toBeNull();
  });

  test("rejects a map that drops an option, leaves [0, 1], or does not sum to 1", () => {
    expect(optionDistribution({ positive: 0.7, negative: 0.3 }, options)).toBeNull();
    expect(
      optionDistribution({ positive: 1.2, negative: -0.1, neutral: -0.1 }, options),
    ).toBeNull();
    expect(optionDistribution({ positive: 0.5, negative: 0.2, neutral: 0 }, options)).toBeNull();
    expect(
      optionDistribution({ positive: Number.NaN, negative: 0, neutral: 0 }, options),
    ).toBeNull();
  });

  test("mass within the tolerance of 1 passes, beyond it is rejected", () => {
    // 1.005 and 0.995 sit inside DISTRIBUTION_SUM_TOLERANCE; 1.02 does not
    expect(
      optionDistribution({ positive: 0.505, negative: 0.5, neutral: 0 }, options),
    ).not.toBeNull();
    expect(
      optionDistribution({ positive: 0.495, negative: 0.5, neutral: 0 }, options),
    ).not.toBeNull();
    expect(optionDistribution({ positive: 0.52, negative: 0.5, neutral: 0 }, options)).toBeNull();
  });

  test("rejects an unexpected label even when the requested options sum to 1", () => {
    expect(optionDistribution({ yes: 0.9, no: 0.1, other: 1 }, ["yes", "no"])).toBeNull();
  });

  test("without an option list only the range and the total mass are checked", () => {
    expect(optionDistribution({ b: 0.2, a: 0.8 }, null)).toEqual({ b: 0.2, a: 0.8 });
    expect(optionDistribution({ b: 0.2, a: 0.5 }, null)).toBeNull();
    expect(optionDistribution({ b: 0.2, a: 0.8 }, [])).toEqual({ b: 0.2, a: 0.8 });
  });

  test("a list, an empty object, or a non-object is never a distribution", () => {
    expect(optionDistribution([0.1, 0.8, 0.1], options)).toBeNull();
    expect(optionDistribution({}, options)).toBeNull();
    expect(optionDistribution({}, null)).toBeNull();
    expect(optionDistribution(0.8, options)).toBeNull();
    expect(optionDistribution(null, options)).toBeNull();
    expect(optionDistribution(undefined, options)).toBeNull();
  });
});

describe("brierScore", () => {
  test("sums (p_i − y_i)² over the keys, in any order", () => {
    // (0.8−1)² + (0.2−0)² = 0.08
    expect(brierScore({ a: 0.8, b: 0.2 }, "a", ["a", "b"])).toBeCloseTo(0.08, 12);
    // wrong gold: 0.64 + 0.64
    expect(brierScore({ a: 0.8, b: 0.2 }, "b", ["b", "a"])).toBeCloseTo(1.28, 12);
    // keys outside the list are not summed
    expect(brierScore({ a: 0.8, b: 0.2, extra: 0 }, "a", ["a", "b"])).toBeCloseTo(0.08, 12);
  });

  test("a key the map lacks reads as probability 0", () => {
    expect(brierScore({ a: 1 }, "c", ["a", "b", "c"])).toBe(2);
    expect(brierScore({ a: 1 }, "a", ["a", "b", "c"])).toBe(0);
  });
});

describe("expectedCalibrationError", () => {
  test("one bin: the gap between its accuracy and its confidence", () => {
    const confident = Array.from({ length: 10 }, () => ({ prob: 0.9, correct: true }));
    expect(expectedCalibrationError(confident)).toBeCloseTo(0.1, 12);
  });

  test("null without a usable sample", () => {
    expect(expectedCalibrationError([])).toBeNull();
    expect(expectedCalibrationError([{ prob: Number.NaN, correct: true }])).toBeNull();
  });

  test("a probability of exactly 1 lands in the last bin", () => {
    const bins = reliabilityBins([
      { prob: 1, correct: true },
      { prob: 0.95, correct: false },
    ]);
    expect(bins).toHaveLength(10);
    expect(bins[9]).toMatchObject({ n: 2, confidence: 0.975, accuracy: 0.5 });
  });
});
