import { expect, test } from "bun:test";
import { type Entry, hosting, JOBS, type PlaceId, pick, type Row, ranked, standing } from "./jobs";
import { WORDS } from "./words";

const video = JOBS.find((j) => j.id === "video") ?? JOBS[0];
const names = JOBS.find((j) => j.id === "names") ?? JOBS[0];

const row = (name: string, at: PlaceId, right: number, p50: number, cost = 0, status = "active") =>
  ({
    key: name,
    at,
    deployment: { deployment_id: name, display: name, status },
    video: { status: "ok", correct: right, items: 20, p50_ms: p50, cost_usd: cost },
  }) as unknown as Row;
const namesOf = (entries: Entry[]) => entries.map((e) => e.row.key);

test("equal scores go by speed, and models no longer offered are left out", () => {
  const rows = [
    row("slow", "cloud", 18, 900),
    row("fast", "cloud", 18, 100),
    row("gone", "cloud", 20, 1, 0, "unavailable"),
    row("third", "cloud", 15, 5),
  ];
  const entries = ranked(rows, video);
  expect(namesOf(entries)).toEqual(["fast", "slow", "third"]);
  const s = standing(entries);
  expect(s?.lead).toBe("tie");
  expect(namesOf(s?.next ?? [])).toEqual(["third"]);
});

test("a lead is clear from six right answers", () => {
  const lead = (a: number, b: number) =>
    standing(ranked([row("a", "cloud", a, 1), row("b", "cloud", b, 1)], video))?.lead;
  expect(lead(18, 13)).toBe("small");
  expect(lead(18, 12)).toBe("clear");
  expect(standing(ranked([row("a", "cloud", 9, 1)], video))?.lead).toBe("alone");
  expect(standing([])).toBeNull();
});

test("speed and price only rank models close to the best score", () => {
  const entries = ranked(
    [
      row("best", "cloud", 20, 900, 0.2),
      row("near", "cloud", 18, 300, 0.1),
      row("weak", "cloud", 10, 10, 0.001),
      row("unpriced", "cloud", 19, 500),
    ],
    video,
  );
  expect(namesOf(pick(entries, "right"))).toEqual(["best", "unpriced", "near"]);
  expect(namesOf(pick(entries, "speed"))).toEqual(["near", "unpriced", "best"]);
  expect(namesOf(pick(entries, "price"))).toEqual(["near", "best"]);
  expect(pick(entries, "price")[0]?.price).toBeCloseTo(5);
});

test("the self-hosting answer needs a close score and says when nothing was tested", () => {
  const verdict = (cloud: number, own?: number) =>
    hosting(
      [row("c", "cloud", cloud, 1), ...(own === undefined ? [] : [row("o", "gpu", own, 1)])],
      video,
    ).verdict;
  expect(verdict(20)).toBe("none");
  expect(verdict(20, 18)).toBe("yes");
  expect(verdict(20, 15)).toBe("maybe-not");
  expect(verdict(20, 10)).toBe("no");
});

test("name finding ranks by strict F1, not by whole texts", () => {
  const spans = (name: string, f1: number, correct: number) =>
    ({
      ...row(name, "cloud", 0, 1),
      spans: {
        status: "ok",
        correct,
        items: 30,
        cost_usd: 0,
        ner: { status: "scored", strict: { f1 } },
      },
    }) as unknown as Row;
  expect(namesOf(ranked([spans("a", 0.8, 29), spans("b", 0.9, 20)], names))).toEqual(["b", "a"]);
});

test("every word has a name and an explanation", () => {
  for (const [name, meaning] of Object.values(WORDS)) {
    expect(name.length).toBeGreaterThan(1);
    expect(meaning.endsWith(".") || meaning.endsWith("?")).toBe(true);
  }
});
