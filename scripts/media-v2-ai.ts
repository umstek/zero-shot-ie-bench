// Make the voices, music and photos of media-v2 with hosted models. Costs a few cents.
// Usage: bun scripts/media-v2-ai.ts <out dir>. Files that exist are kept, never remade.
import { existsSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const out = process.argv[2] ?? "";
const key = process.env.OPENROUTER_API_KEY;
if (!out || !key) throw new Error("Usage: bun scripts/media-v2-ai.ts <out dir>, with a key set");

interface Item {
  id: string;
  kind: string;
  prompt: string;
  options: string[];
  answer: string;
  file: string;
}
const items: (Item & { made_with: string; script: string })[] = [];

async function post(path: string, body: object) {
  const r = await fetch(`https://openrouter.ai/api/v1${path}`, {
    method: "POST",
    headers: { authorization: `Bearer ${key}`, "content-type": "application/json" },
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(100_000),
  });
  if (!r.ok) throw new Error(`${r.status} ${(await r.text()).slice(0, 300)}`);
  return r;
}

async function ffmpeg(input: Uint8Array, args: string[]) {
  const p = Bun.spawn(["ffmpeg", "-y", "-loglevel", "error", ...args], {
    stdin: input,
    stderr: "pipe",
  });
  if (await p.exited) throw new Error(await new Response(p.stderr).text());
}

/** 16 kHz mono WAV without metadata. `raw` is 24 kHz PCM without a header. */
const wav = (bytes: Uint8Array, file: string, raw = false) =>
  ffmpeg(bytes, [
    ...(raw ? ["-f", "s16le", "-ar", "24000", "-ac", "1"] : []),
    ...["-i", "-", "-t", "20", "-ar", "16000", "-ac", "1"],
    ...["-map_metadata", "-1", "-fflags", "+bitexact", join(out, file)],
  ]);

const jobs: (() => Promise<void>)[] = [];
function add(item: Item, made_with: string, script: string, make: () => Promise<void>) {
  items.push({ ...item, made_with, script });
  if (existsSync(join(out, item.file))) return;
  jobs.push(() => make().catch((e) => console.log(`${item.id}: ${e.message}`)));
}

const VOICE = "google/gemini-3.8-flash-lite-tts";
function speech(item: Omit<Item, "kind" | "file">, text: string, voice: string) {
  const file = `${item.id}.wav`;
  add({ ...item, kind: "speech", file }, VOICE, text, async () => {
    const r = await post("/audio/speech", {
      model: VOICE,
      input: text,
      voice,
      response_format: "pcm",
    });
    await wav(new Uint8Array(await r.arrayBuffer()), file, true);
  });
}

// ID, question, options, then text and answer for each half of the pair
const SPEECH: [string, string, string[], [string, string], [string, string]][] = [
  [
    "sp-01",
    "Where does the caller want to go?",
    ["Leeds", "York"],
    ["I need a ticket to York. Sorry, I mean Leeds.", "Leeds"],
    ["I need a ticket to Leeds. Sorry, I mean York.", "York"],
  ],
  [
    "sp-02",
    "Which day does not work for the caller?",
    ["Tuesday", "Friday"],
    ["Tuesday is fine for me, but I can't do Friday.", "Friday"],
    ["Friday is fine for me, but I can't do Tuesday.", "Tuesday"],
  ],
  [
    "sp-03",
    "How many bags does the caller ask for?",
    ["fifteen", "fifty"],
    ["Hello, could you please send us fifteen bags of flour?", "fifteen"],
    ["Hello, could you please send us fifty bags of flour?", "fifty"],
  ],
  [
    "sp-04",
    "Which gate should passengers go to now?",
    ["B6", "D6"],
    ["The flight to Oslo has moved from gate D six to gate B six.", "B6"],
    ["The flight to Oslo has moved from gate B six to gate D six.", "D6"],
  ],
  [
    "sp-05",
    "Does the message say what time to collect the parcel?",
    ["yes", "no"],
    ["Your parcel is ready. Please collect it from desk four.", "no"],
    ["Your parcel is ready. Please collect it at four o'clock.", "yes"],
  ],
];
for (const [id, prompt, options, a, b] of SPEECH) {
  speech({ id: `${id}a`, prompt, options, answer: a[1] }, a[0], "Kore");
  speech({ id: `${id}b`, prompt, options, answer: b[1] }, b[0], "Kore");
}

// One sentence in close languages: "The shop is closed today, but it opens again tomorrow morning."
const IBERIAN = ["Spanish", "Portuguese", "Italian"];
const GERMANIC = ["German", "Dutch", "Danish"];
const SOUTH_ASIAN = ["Sinhala", "Tamil", "Hindi"];
const LANGUAGES: [string, string, string[], string][] = [
  [
    "sl-01",
    "Spanish",
    IBERIAN,
    "La tienda está cerrada hoy, pero vuelve a abrir mañana por la mañana.",
  ],
  ["sl-02", "Portuguese", IBERIAN, "A loja está fechada hoje, mas volta a abrir amanhã de manhã."],
  ["sl-03", "Italian", IBERIAN, "Il negozio è chiuso oggi, ma riapre domani mattina."],
  [
    "sl-04",
    "German",
    GERMANIC,
    "Der Laden ist heute geschlossen, aber er öffnet morgen früh wieder.",
  ],
  [
    "sl-05",
    "Dutch",
    GERMANIC,
    "De winkel is vandaag gesloten, maar morgenochtend gaat hij weer open.",
  ],
  ["sl-06", "Sinhala", SOUTH_ASIAN, "අද කඩය වහලා. ඒත් හෙට උදේ ආයෙත් අරිනවා."],
  ["sl-07", "Tamil", SOUTH_ASIAN, "இன்று கடை மூடியிருக்கிறது. ஆனால் நாளை காலை மீண்டும் திறக்கும்."],
  ["sl-08", "Hindi", SOUTH_ASIAN, "आज दुकान बंद है, लेकिन कल सुबह फिर खुलेगी।"],
];
for (const [id, answer, options, text] of LANGUAGES)
  speech({ id, prompt: "Which language is this person speaking?", options, answer }, text, "Puck");

const MUSIC = "google/lyria-3-clip-preview";
const INSTRUMENTS = ["piano", "violin", "trumpet", "acoustic guitar"];
for (const [i, answer] of INSTRUMENTS.entries()) {
  const id = `in-0${i + 1}`;
  const file = `${id}.wav`;
  const script = `A calm original melody played by one solo ${answer}. No other instruments, no drums, no voice.`;
  const prompt = "Which instrument is playing?";
  add(
    { id, kind: "music", prompt, options: INSTRUMENTS, answer, file },
    MUSIC,
    script,
    async () => {
      const r = await post("/chat/completions", {
        model: MUSIC,
        stream: true,
        modalities: ["text", "audio"],
        messages: [{ role: "user", content: script }],
      });
      const parts: Buffer[] = [];
      for (const line of (await r.text()).split("\n")) {
        if (!line.startsWith("data: {")) continue;
        const data = JSON.parse(line.slice(6)).choices?.[0]?.delta?.audio?.data;
        if (data) parts.push(Buffer.from(data, "base64"));
      }
      if (!parts.length) throw new Error("no audio in the reply");
      await wav(Buffer.concat(parts), file);
    },
  );
}

const PHOTO = "black-forest-labs/flux-3-image-klein";
// ID, question, options, answer, what the photo model was asked for
const PHOTOS: [string, string, string[], string, string][] = [
  [
    "ph-01",
    "What is the cat lying on?",
    ["sofa", "rug", "windowsill"],
    "windowsill",
    "Phone photo of a ginger cat asleep on a wooden windowsill, a green sofa and a rug visible in the room behind",
  ],
  [
    "ph-02",
    "What is the weather like?",
    ["raining", "snowing", "sunny"],
    "raining",
    "Street photo of a person with a yellow umbrella in heavy rain at dusk, puddles on the road",
  ],
  [
    "ph-03",
    "How many bicycles are there?",
    ["two", "three", "four"],
    "three",
    "Photo of exactly three red bicycles parked side by side against a plain white wall, full view",
  ],
  [
    "ph-04",
    "Is anyone sitting on the bench?",
    ["yes", "no"],
    "no",
    "Photo of an empty park bench under a tree in autumn, a forgotten blue backpack on the bench, no people",
  ],
  [
    "ph-05",
    "What is on the white plate?",
    ["pancakes", "fried eggs", "noodles"],
    "fried eggs",
    "Overhead photo of two fried eggs on a white plate, with a stack of pancakes on a separate wooden board beside it",
  ],
  [
    "ph-06",
    "Is the shop open or closed?",
    ["open", "closed"],
    "closed",
    "Photo of a small bakery door with a hanging sign that clearly reads CLOSED, warm light inside",
  ],
  [
    "ph-07",
    "What is the man carrying?",
    ["guitar", "ladder", "broom"],
    "ladder",
    "Photo of a man in blue overalls carrying a metal ladder past a wall with a guitar painted on it",
  ],
  [
    "ph-08",
    "Which is closer to the camera, the dog or the boat?",
    ["dog", "boat"],
    "dog",
    "Photo of a brown dog sitting on a beach in the foreground with a small white sailing boat far away on the sea",
  ],
];
for (const [id, prompt, options, answer, script] of PHOTOS) {
  const file = `${id}.jpg`;
  add({ id, kind: "photo", prompt, options, answer, file }, PHOTO, script, async () => {
    const r = await post("/images", { model: PHOTO, prompt: script, n: 1 });
    const j = (await r.json()) as { data?: { b64_json?: string }[]; usage?: unknown };
    const b64 = j.data?.[0]?.b64_json;
    if (!b64) throw new Error(`no image: ${JSON.stringify(j).slice(0, 200)}`);
    const args = ["-i", "-", "-vf", "scale=960:-2", "-q:v", "3", "-map_metadata", "-1"];
    await ffmpeg(Buffer.from(b64, "base64"), [...args, join(out, file)]);
    console.log(id, JSON.stringify(j.usage ?? null).slice(0, 160));
  });
}

await Promise.all(
  Array.from({ length: 8 }, async () => {
    for (let j = jobs.shift(); j; j = jobs.shift()) await j();
  }),
);
writeFileSync(join(out, "items-ai.json"), JSON.stringify(items, null, 1));
const missing = items.filter((i) => !existsSync(join(out, i.file))).map((i) => i.id);
console.log(`${items.length} items, missing: ${missing.join(" ") || "none"}`);
