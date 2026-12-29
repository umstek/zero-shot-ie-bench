import { type ReactNode, useEffect, useId, useState } from "react";
import { createPortal } from "react-dom";
import { WORDS, type WordId } from "../lib/words";

/** A hard word with its explanation on hover, focus or tap. `inside` is for text that
 *  already sits in a button, which takes the focus itself. */
export function Term({
  word,
  children,
  inside = false,
}: {
  word: WordId;
  children?: ReactNode;
  inside?: boolean;
}) {
  const id = useId();
  const [at, setAt] = useState<{ left: number; top: number } | null>(null);
  const [name, meaning] = WORDS[word];
  const open = (el: HTMLElement) => {
    const box = el.getBoundingClientRect();
    const left = Math.max(8, Math.min(box.left, document.documentElement.clientWidth - 288));
    setAt({ left, top: box.bottom + 6 });
  };
  const close = () => setAt(null);
  useEffect(() => {
    if (!at) return;
    const key = (e: KeyboardEvent) => e.key === "Escape" && setAt(null);
    const hide = () => setAt(null);
    // the box is placed on the screen, so it must not stay behind while the page moves
    window.addEventListener("scroll", hide, { capture: true, passive: true });
    window.addEventListener("keydown", key);
    return () => {
      window.removeEventListener("scroll", hide, { capture: true });
      window.removeEventListener("keydown", key);
    };
  }, [at]);
  // in the page itself, so that no table can cut it off or cover it
  const box =
    at &&
    createPortal(
      <span role="tooltip" id={id} className="term-box" style={at}>
        <strong>{name}</strong> {meaning}
      </span>,
      document.body,
    );
  if (inside)
    return (
      <span className="term" onPointerEnter={(e) => open(e.currentTarget)} onPointerLeave={close}>
        {children ?? name}
        {box}
      </span>
    );
  return (
    <button
      type="button"
      className="term term-button"
      aria-describedby={at ? id : undefined}
      onPointerEnter={(e) => open(e.currentTarget)}
      onPointerLeave={close}
      onFocus={(e) => open(e.currentTarget)}
      onBlur={close}
      onClick={(e) => open(e.currentTarget)}
    >
      {children ?? name}
      {box}
    </button>
  );
}
