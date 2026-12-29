import { Link, useSearch } from "@tanstack/react-router";
import { useMemo, useSyncExternalStore } from "react";
import { type At, PLACES, type Row } from "../lib/jobs";
import { v2Rows } from "../lib/v2";
import { useBoardData } from "../queries/data";

const never = () => () => {};

/** The page address, but empty for the first render: the served page was made
 *  without it, and React must start from the same content. */
export function usePageSearch() {
  const search = useSearch({ strict: false }) as Record<string, string | undefined>;
  const ready = useSyncExternalStore(
    never,
    () => true,
    () => false,
  );
  return ready ? search : {};
}

export function useRows(): Row[] {
  const { deployments, runs } = useBoardData();
  return useMemo(
    () =>
      PLACES.flatMap(({ id, place }) =>
        v2Rows(deployments, runs, place).map((r) => ({ ...r, at: id })),
      ),
    [deployments, runs],
  );
}

export const placeTitle = (at: At) => PLACES.find((p) => p.id === at)?.title ?? "All";

export function PlaceSwitch({ at, all = false }: { at: At; all?: boolean }) {
  const choices: { id: At; title: string }[] = [
    ...PLACES,
    ...(all ? [{ id: "all" as const, title: "All" }] : []),
  ];
  return (
    <nav className="switch" aria-label="Where the model runs">
      {choices.map(({ id, title }) => (
        <Link
          key={id}
          to="."
          search={(old: Record<string, unknown>) => ({ ...old, at: id })}
          resetScroll={false}
          activeProps={{ className: "" }}
          className={id === at ? "on" : undefined}
          aria-current={id === at ? "true" : undefined}
        >
          {title}
        </Link>
      ))}
    </nav>
  );
}
