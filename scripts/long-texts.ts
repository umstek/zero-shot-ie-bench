// Long texts for decision/long-v2, made from code so that every answer can be checked.
// Each text is a log or a set of minutes of about 1,000 words. One entry, or two that
// must be read together, decide the answer; the wrong options also appear in the text.
import assert from "node:assert/strict";

export type Long = { id: string; ask: string; options: string[]; gold: string; text: string };

/** A small fixed-seed generator: the same texts on every machine. */
function dice(seed: number) {
  let state = seed;
  return (n: number) => {
    state = (state * 48271) % 2147483647;
    return state % n;
  };
}

const PEOPLE = ["Ana Reed", "Ben Cole", "Cara Holt", "Dev Shah", "Eva Lind", "Finn Moss"];
const ROOMS = ["Room 12", "Room 15", "Room 21", "Room 24", "Room 33", "Room 36"];
const JOBS = [
  (r: string) => `cleaned the windows in ${r} and emptied the bins`,
  (r: string) => `oiled the door of ${r}, which had been noisy since last week`,
  (r: string) => `checked the smoke alarm in ${r} and found that it worked as it should`,
  (r: string) => `moved four chairs and a table out of ${r} for an event in the hall`,
  (r: string) => `tested the sockets in ${r} and wrote the results in the blue folder`,
  (r: string) => `took the curtains of ${r} to the laundry and hung up the spare ones`,
  (r: string) => `measured ${r} for a new carpet and sent the numbers to the supplier`,
];
const MONTHS = ["March", "April", "May"];

/** Forty ordinary entries, with the deciding ones put in at fixed places. */
function log(seed: number, title: string, special: Record<number, string>) {
  const roll = dice(seed);
  const lines = Array.from({ length: 40 }, (_, i) => {
    const day = 1 + ((i * 2) % 28);
    const date = `${day} ${MONTHS[Math.floor((i * 2) / 28)]}`;
    const room = ROOMS[roll(ROOMS.length)] as string;
    const job = JOBS[roll(JOBS.length)] as (typeof JOBS)[number];
    return `${date}: ${special[i] ?? `${PEOPLE[roll(PEOPLE.length)]} ${job(room)}. The work took ${2 + roll(5)} hours and nothing else was needed.`}`;
  });
  return `${title}\n\n${lines.join("\n")}`;
}

const TITLE = "Maintenance log of the Harbour House, March to May";

export const LONG: Long[] = [
  {
    id: "lo-01",
    ask: "In which room was a water leak found?",
    options: ["Room 24", "Room 12", "Room 33", "Room 21"],
    gold: "Room 24",
    text: log(11, TITLE, {
      3: "Dev Shah looked for a water leak in Room 12 after a call from a guest, but the floor was dry.",
      27: "Eva Lind found a water leak behind the radiator in Room 24 and closed the valve.",
    }),
  },
  {
    id: "lo-02",
    ask: "Who has the key to the roof now?",
    options: ["Ana Reed", "Ben Cole", "Cara Holt", "Finn Moss"],
    gold: "Cara Holt",
    text: log(23, TITLE, {
      2: "Ana Reed was given the only key to the roof.",
      14: "Ana Reed handed the only key to the roof to Ben Cole before her holiday.",
      33: "Ben Cole handed the only key to the roof to Cara Holt.",
      36: "Finn Moss asked for the key to the roof, but he did not get it.",
    }),
  },
  {
    id: "lo-03",
    ask: "Which room had its heater replaced twice?",
    options: ["Room 12", "Room 15", "Room 33", "Room 36"],
    gold: "Room 15",
    text: log(37, TITLE, {
      5: "Ben Cole replaced the heater in Room 15 with a new one.",
      12: "Dev Shah replaced the heater in Room 36 with a new one.",
      21: "Cara Holt replaced the heater in Room 33 with a new one.",
      31: "Eva Lind replaced the heater in Room 15 with a stronger one.",
    }),
  },
  {
    id: "lo-04",
    ask: "What was the final price agreed for the new lift?",
    options: ["41,000 euros", "44,000 euros", "46,500 euros", "52,000 euros"],
    gold: "44,000 euros",
    text: log(41, TITLE, {
      4: "Finn Moss received a first offer of 52,000 euros for the new lift.",
      16: "Finn Moss received a second offer of 46,500 euros for the new lift and accepted it.",
      26: "The lift company made a mistake in its sums. Finn Moss and the company agreed a final price of 44,000 euros for the new lift, instead of the earlier 46,500.",
      34: "A different company offered a new lift for 41,000 euros. Finn Moss refused, because the contract was already signed.",
    }),
  },
  {
    id: "lo-05",
    ask: "Who broke the window in Room 21?",
    options: ["Ana Reed", "Dev Shah", "Eva Lind", "Finn Moss"],
    gold: "Finn Moss",
    text: log(53, TITLE, {
      6: "Eva Lind reported that the window in Room 21 was broken. She did not know who had done it.",
      19: "Dev Shah put a new window in Room 21.",
      29: "Finn Moss told the manager that he had broken the window in Room 21 with a ladder, and he said sorry.",
    }),
  },
  {
    id: "lo-06",
    ask: "Which was repaired first?",
    options: ["the fridge", "the gate", "the piano", "the boiler"],
    gold: "the fridge",
    text: log(67, TITLE, {
      1: "Ana Reed noted that the gate, the boiler, the fridge and the piano all needed a repair.",
      8: "Cara Holt repaired the fridge.",
      13: "Ben Cole repaired the gate.",
      24: "Dev Shah repaired the piano.",
      37: "Eva Lind repaired the boiler.",
    }),
  },
  {
    id: "lo-07",
    ask: "On which date will the fire drill take place?",
    options: ["3 June", "10 June", "24 June", "17 June"],
    gold: "17 June",
    text: log(71, TITLE, {
      7: "Eva Lind set the fire drill for 3 June.",
      17: "Eva Lind moved the fire drill from 3 June to 24 June.",
      28: "The fire service cannot come on 24 June, so Eva Lind moved the fire drill to 17 June.",
      35: "Ana Reed booked a painter for 10 June.",
    }),
  },
  {
    id: "lo-08",
    ask: "Which of these jobs was never finished?",
    options: ["painting the hall", "cleaning the pool", "fixing the bell", "sorting the store"],
    gold: "fixing the bell",
    text: log(83, TITLE, {
      0: "Ben Cole started painting the hall, fixing the bell, cleaning the pool and sorting the store.",
      10: "Ben Cole finished painting the hall.",
      18: "Ben Cole stopped fixing the bell because a part was missing. The part is no longer made, so the bell will stay broken.",
      25: "Ben Cole finished cleaning the pool.",
      32: "Ben Cole finished sorting the store.",
    }),
  },
];

export function checkLong() {
  for (const { id, options, gold, text } of LONG) {
    assert(options.includes(gold) && new Set(options).size === options.length, id);
    for (const option of options)
      assert(
        text.toLowerCase().includes(option.toLowerCase()),
        `${id}: ${option} is not in the text`,
      );
    const words = text.split(/\s+/).length;
    assert(words > 700 && words < 1300, `${id}: ${words} words`);
  }
  // each place in the list is the answer equally often
  const places = LONG.map((l) => l.options.indexOf(l.gold));
  for (const at of [0, 1, 2, 3])
    assert.equal(places.filter((p) => p === at).length, 2, `place ${at}`);
}

if (import.meta.main) {
  checkLong();
  for (const l of LONG) console.log(l.id, l.gold, l.text.split(/\s+/).length, "words");
  console.log(`\n${LONG[1]?.text}`);
}
