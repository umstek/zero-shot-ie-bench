// Typed fields keep the raw answers (value, span, p_null, confidence). A NER
// question asks for one list of names per label and returns span triples.
import { type Adapter, AdapterError } from "./types.ts";
import { inputText, mergeUsage, postJson } from "./wire.ts";

type Triple = [number, number, string];

/** One list field per label. The rule on repeats is part of every NER suite. */
export function nerFields(labels: readonly string[]): Record<string, unknown> {
  const ask = (l: string) => `Every ${l} named in the text, once for each time it appears`;
  return Object.fromEntries(
    labels.map((l) => [l, { type: "list", items: "text", instructions: ask(l) }]),
  );
}

/** Span triples in code points. Some models return the name without a position;
 *  then it takes the next free place in the text, longest names first. */
export function nerSpans(
  answers: Record<string, unknown>,
  labels: readonly string[],
  text: string,
) {
  const chars = [...text];
  const word = (c?: string) => c !== undefined && /[\p{L}\p{N}]/u.test(c);
  const triples: Triple[] = [];
  const loose: { name: string; label: string }[] = [];
  const add = (start: number, end: number, label: string) => {
    if (!triples.some((t) => t[0] === start && t[1] === end && t[2] === label))
      triples.push([start, end, label]);
  };
  for (const label of labels) {
    const row = (answers[label] ?? {}) as { value?: unknown; spans?: unknown };
    if (row.value != null && !Array.isArray(row.value))
      return { prediction: null, error: `not a list of names: ${label}` };
    const names = Array.isArray(row.value) ? row.value : [];
    const spans = Array.isArray(row.spans) ? row.spans : [];
    for (const [i, name] of names.entries()) {
      if (typeof name !== "string" || !name)
        return { prediction: null, error: `not a name: ${JSON.stringify(name)}` };
      const s = spans[i];
      // A position is used only when it holds the name.
      if (Array.isArray(s) && s[0] >= 0 && chars.slice(s[0], s[1]).join("") === name)
        add(s[0], s[1], label);
      else loose.push({ name, label });
    }
  }
  for (const { name, label } of loose.sort((a, b) => b.name.length - a.name.length)) {
    const want = [...name];
    const places: [number, number][] = [];
    for (let at = 0; at + want.length <= chars.length; at++) {
      const end = at + want.length;
      if (!want.every((c, k) => c === chars[at + k])) continue;
      if (word(chars[at - 1]) && word(want[0])) continue;
      if (word(chars[end]) && word(want.at(-1))) continue;
      places.push([at, end]);
    }
    // Dropping an invented name would hide a mistake.
    if (!places.length) return { prediction: null, error: `name not in the text: ${name}` };
    const free = (own: boolean) =>
      places.find(
        ([at, end]) => !triples.some((t) => (!own || t[2] === label) && t[0] < end && at < t[1]),
      );
    // With no free place left, a second label for the same words still counts as an answer.
    const place = free(false) ?? free(true);
    if (place) add(...place, label);
  }
  triples.sort((a, b) => a[0] - b[0] || a[1] - b[1] || (a[2] < b[2] ? -1 : 1));
  return { prediction: triples, error: null };
}

const MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split(" ");

/** The value of a date or number field that a text-only model copied from the document.
 *  Text that is not a clear date or number stays as it is, and so counts as wrong. */
export function fromText(type: unknown, said: unknown): unknown {
  if (typeof said !== "string") return said;
  const text = said.trim();
  if (!text) return null;
  if (type === "number") {
    const digits = text.replace(/^[A-Z]{3}\s+|^[$€£]\s*/, "").replace(/,(?=\d{3})/g, "");
    return /^-?\d+(\.\d+)?$/.test(digits) ? Number(digits) : said;
  }
  if (type === "date") {
    const [, day, name = "", year] = /^(\d{1,2}) ([A-Za-z]{3,9}) (\d{4})$/.exec(text) ?? [];
    const month = MONTHS.indexOf(name.slice(0, 3).toLowerCase()) + 1;
    if (day && month) return `${year}-${String(month).padStart(2, "0")}-${day.padStart(2, "0")}`;
  }
  return said;
}

/** A picture goes in the documented `assets` map; without a state it is read on its own. */
function extractionInput(item: Parameters<typeof inputText>[0]): Record<string, unknown> {
  const { media, text } = item.input as {
    text?: string | null;
    media?: { type: string; mime: string; data?: string };
  };
  if (media?.type !== "image" || text) return { state: inputText(item) };
  if (!media.data) throw new AdapterError("media item without its bytes", 400, null);
  const format = media.mime.split("/")[1];
  return { assets: { page: { type: "image", format, data_base64: media.data } } };
}

function extractor(workers: boolean): Adapter {
  const id = workers ? "workers-ai.extract" : "openrouter.extractions";
  return {
    id,
    async send(req, ctx) {
      const account = ctx.auth.CLOUDFLARE_ACCOUNT_ID;
      if (workers && !account) throw new AdapterError("Missing Cloudflare account", 400, null);
      const url = workers
        ? `${ctx.baseUrl}/accounts/${encodeURIComponent(account ?? "")}/ai/run/${ctx.endpoint}`
        : new URL("/api/alpha/extractions", ctx.baseUrl).href;
      const key = workers ? ctx.auth.CLOUDFLARE_AUTH_TOKEN : ctx.auth.OPENROUTER_API_KEY;
      const results = [];
      const usage = [];
      if (!req.items.length) throw new AdapterError("empty request", 400, null);
      for (const item of req.items) {
        const q = item.question as {
          type: string;
          fields?: Record<string, unknown>;
          options?: string[];
        };
        const labels = q?.type === "ner-labels" ? (q.options ?? []) : null;
        const fields = labels ? nerFields(labels) : q?.type === "typed-extract" ? q.fields : null;
        if (!fields || !Object.keys(fields).length)
          throw new AdapterError("Expected typed-extract fields", 400, null);
        // some models take text fields only; their answers are read back into the asked type
        const textOnly = !labels && ctx.params?.text_fields === true;
        const typeOf = (k: string) => (fields[k] as { type?: unknown }).type;
        const asked = textOnly
          ? Object.fromEntries(
              Object.entries(fields).map(([k, f]) => [
                k,
                { type: "text", instructions: (f as { instructions?: string }).instructions },
              ]),
            )
          : fields;
        const payload = (await postJson(
          url,
          {
            model: workers ? ctx.endpoint.split("/").at(-1) : ctx.endpoint,
            ...(workers ? { state: inputText(item) } : extractionInput(item)),
            fields: asked,
          },
          ctx,
          id,
          key,
        )) as { success?: boolean; result?: unknown } | null;
        const data = (workers ? payload?.result : payload) as
          | { answers?: Record<string, unknown>; usage?: unknown }
          | undefined;
        const answers = data?.answers;
        if (
          payload?.success === false ||
          !answers ||
          !Object.keys(fields).every((k) => Object.hasOwn(answers, k))
        )
          throw new AdapterError("Incomplete typed extraction response", null, null);
        const answer = labels
          ? nerSpans(answers, labels, inputText(item))
          : {
              prediction: textOnly
                ? Object.fromEntries(
                    Object.entries(answers).map(([k, a]) => {
                      const row = a as { value?: unknown };
                      return [k, { ...row, value: fromText(k in fields && typeOf(k), row.value) }];
                    }),
                  )
                : answers,
              error: null,
            };
        results.push({ item_id: item.item_id, prob: null, ...answer });
        usage.push(data?.usage);
      }
      return { model_id: req.model_id, results, compute_ms: 0, usage: mergeUsage(usage) };
    },
  };
}
const openrouter = extractor(false);
export const extractionAdapters = [extractor(true), openrouter];

/** Decision models that also extract use the other route for those questions. */
export const isExtraction = (req: Parameters<Adapter["send"]>[0]) =>
  req.items.some((i) =>
    ["ner-labels", "typed-extract"].includes(
      (i.question as { type?: string } | undefined)?.type ?? "",
    ),
  );
export const sendOpenrouterExtraction = openrouter.send;
