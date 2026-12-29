import { type ReactNode, useMemo, useState } from "react";
import type { WordId } from "../lib/words";
import { Term } from "./term";

export interface Column<T> {
  id: string;
  label: string;
  /** the explanation of the title; only the model name needs none */
  word?: WordId;
  /** what the column sorts by; null always goes last */
  value: (row: T) => number | string | null;
  show: (row: T) => ReactNode;
  /** small numbers are better, so the first click sorts them up */
  low?: boolean;
}

export type Sort = { id: string; down: boolean };

export function sortRows<T>(rows: T[], columns: Column<T>[], sort: Sort): T[] {
  const column = columns.find((c) => c.id === sort.id);
  if (!column) return rows;
  return [...rows].sort((a, b) => {
    const [x, y] = [column.value(a), column.value(b)];
    if (x === null || y === null) return Number(x === null) - Number(y === null);
    const order = typeof x === "string" ? x.localeCompare(String(y), "en") : Number(x) - Number(y);
    return sort.down ? -order : order;
  });
}

const FIRST = 10;

export function DataTable<T>({
  rows,
  columns,
  start,
  keyOf,
  caption,
}: {
  rows: T[];
  columns: Column<T>[];
  start: Sort;
  keyOf: (row: T) => string;
  caption: string;
}) {
  const [picked, setSort] = useState<Sort>(start);
  const [all, setAll] = useState(false);
  // another job may not have the column that was sorted by
  const sort = columns.some((c) => c.id === picked.id) ? picked : start;
  const sorted = useMemo(() => sortRows(rows, columns, sort), [rows, columns, sort]);
  const shown = all ? sorted : sorted.slice(0, FIRST);
  return (
    <>
      <div className={all ? "sheet sheet-tall" : "sheet"}>
        <table className="data-table">
          <caption className="sr-only">{caption}</caption>
          <thead>
            <tr>
              {columns.map((c) => {
                const on = sort.id === c.id;
                const down = on ? !sort.down : !c.low && c.id !== "model";
                return (
                  <th
                    key={c.id}
                    scope="col"
                    aria-sort={on ? (sort.down ? "descending" : "ascending") : undefined}
                  >
                    <button
                      type="button"
                      className="th-sort"
                      onClick={() => setSort({ id: c.id, down })}
                    >
                      {c.word ? (
                        <Term word={c.word} inside>
                          {c.label}
                        </Term>
                      ) : (
                        c.label
                      )}
                      <span className="th-arrow" aria-hidden="true">
                        {on ? (sort.down ? "▼" : "▲") : "↕"}
                      </span>
                    </button>
                  </th>
                );
              })}
            </tr>
          </thead>
          <tbody>
            {shown.map((row) => (
              <tr key={keyOf(row)}>
                {columns.map((c) => (
                  <td key={c.id}>{c.show(row)}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {rows.length === 0 && <p className="muted">No model fits. Remove a filter.</p>}
      {rows.length > FIRST && (
        <button type="button" className="btn show-all" onClick={() => setAll(!all)}>
          {all ? `Show the first ${FIRST}` : `Show all ${rows.length}`}
        </button>
      )}
    </>
  );
}
