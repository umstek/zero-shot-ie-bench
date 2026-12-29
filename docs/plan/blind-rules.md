# Blind review rules

Work alone, using only these rules and the review file. Do not look up the project,
discuss items or use a model. Review only languages you read fluently.

## Votes

Each review line has a `code`, `task`, `lang`, `input` and `options`. Return one JSON
object per line, for every code, with exactly these keys:

| Key | Value |
|---|---|
| `code` | Copied from the review line |
| `reviewer` | Your assigned pseudonym: 1–64 lowercase letters, digits, `-` or `_`, starting with a letter or digit. Never a name or address. |
| `answer` | See the task rules below |
| `confidence` | Number from 0 to 1 |
| `ambiguous` | `true` if another answer is also reasonable under these rules, otherwise `false` |
| `reason` | Short string explaining the answer. Name the other reading if ambiguous. |

Judge the text as written. If an item is ambiguous or defective, still give your best
answer, set `ambiguous` to `true` and explain.

## `choice`

Answer with one option, copied exactly.

**Sentiment** (positive, negative, neutral). Choose the speaker's overall evaluation.
Respect sarcasm and negation. A quoted rating alone, an objective fact, or balanced
evidence without a clear stance is neutral.

**Topic** (technology, business, sports, politics). Choose the main reported event:

- business: market outcomes and deals
- technology: engineering changes
- politics: public policy and votes
- sports: athletic performance and competition rules

## `ner-labels`

Answer with a list of `[start, end, label]` triples, or `[]` if nothing qualifies.

- Count offsets in Unicode code points from 0. `end` is exclusive. Spaces, punctuation,
  emoji and combining marks all count.
- Use only the labels in that line's `options`.
- Mark every occurrence, including repeats. Spans must not overlap.
- Preserve case, accents and internal punctuation. Leave out surrounding spaces and
  sentence punctuation.
- Leave out titles, generic nouns and the English possessive `'s`.
- Keep case endings attached to a name, including Turkish suffixes after an apostrophe.
  Leave out separate words such as prepositions and postpositions.

| Label | Mark |
|---|---|
| `person` | The full name present at each mention |
| `company` | A named commercial entity |
| `product` | A named offering, including its model number |
| `location` | A named place or site |
| `tracking_code` | The shipment tracking ID, not an order or other reference |
| `destination_city` | Where the shipment is going, not its origin |
| `carrier` | The named delivery company |
| `meeting_date` | The current meeting date, not a superseded one |
| `start_time` | The current meeting start, not its end |
| `room` | The named meeting room |

## `fields`

Answer with a list of values in the order of `options`. Each option gives a field name
and its type. Use JSON `null` for any value the text does not state.

- `invoice_number` (text): the invoice ID as a string. Keep leading zeros. Other
  document IDs do not count.
- `due_date` (date): the current payment due date as `YYYY-MM-DD`.
- `total_due` (number): the explicitly stated total due, without currency or thousands
  separators. Never infer it from a subtotal, tax or estimate.
