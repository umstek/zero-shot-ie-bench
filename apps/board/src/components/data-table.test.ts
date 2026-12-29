import { expect, test } from "bun:test";
import { type Column, sortRows } from "./data-table";

type R = { name: string; ms: number | null };
const columns: Column<R>[] = [
  { id: "name", label: "Name", value: (r) => r.name, show: (r) => r.name },
  { id: "ms", label: "Time", word: "typical", value: (r) => r.ms, show: (r) => r.ms },
];
const rows: R[] = [
  { name: "b", ms: null },
  { name: "a", ms: 20 },
  { name: "c", ms: 3 },
];
const order = (id: string, down: boolean) =>
  sortRows(rows, columns, { id, down })
    .map((r) => r.name)
    .join("");

test("rows without a value go last in both directions", () => {
  expect(order("ms", false)).toBe("cab");
  expect(order("ms", true)).toBe("acb");
  expect(order("name", false)).toBe("abc");
});
