# V2 questionnaires and review rules

The linked YAML files are the proposed questionnaires and keys. References to v1 mean
byte-identical prompts, including option order. Never append reviewer guidance to
those requests. A new instruction or definition is a separate experiment.

## Choice

| Pool | Decision |
|---|---|
| [Mixed](../../suites/decision/mixed-v2/draft.yaml) | Keep mp-001–009, 011–012, 014, 016–017, 019, 023–033, 040, 042–043, 048. Add mx-101–118 to balance labels within each task. Retain mp-033 because share movement is the reported event. |
| Disputed readings | Move mp-010, 013, 015, 035–038, 041, 044–047 to review. The draft lists plausible readings. Preserve raw votes and report agreement. No automatic credit for matching a suggested alternative. |
| Sarcasm | Move mp-018, 020–022 to a separate challenge slice. Keep difficult negatives in core without letting sarcasm dictate the class distribution. |
| Remove | Retire mp-034 from v2 because the agent switches players without explanation. Retire mp-039 because a donation has no matching topic. Keep both in v1. |
| [Contrasts](../../suites/decision/contrast-v2/draft.yaml) | Change the event while keeping the subject, or change an incidental cue while preserving the answer. Report both-correct per pair, split by invariant vs flip. |
| [Hard](../../suites/decision/hard-v2/draft.yaml) | Misleading sentiment and topic cues, and short policies applied to a case. Scored apart from the core. Its prompt states every rule the reviewers had. |
| [Languages](../../suites/decision/multilingual-v2/draft.yaml) | Keep the parallel multilingual suite unchanged. Add locally worded probes in each existing language. Namespaced IDs prevent accidental pairing across languages. Review idioms, negation and polarity locally. |

**Sentiment.** Choose the speaker’s overall evaluation. Respect sarcasm and negation.
A quoted rating alone, an objective fact or balanced evidence without a clear stance is neutral.
**Topic.** Label the main reported event. Market outcomes and deals are business,
engineering changes are technology, public policy and votes are politics, and athletic
performance and competition rules are sports. If two editors could reasonably route
the headline differently under these rules, keep it diagnostic.

**Unscored pair.** ct-04 quotes a label that reads "Excellent" or "Terrible". The
reviewers were told that a quoted rating alone is neutral. The v2 prompt for mixed and
contrast questions does not say so, and nearly every model missed it. The pair stays in
the suite but not in the pair score. The hard pool's prompt states the rule.

**Vague words.** Read each text as if you had never seen the task. If a word has a
second meaning that changes the answer, name the setting in the text. One reviewer took
"would never return" to be about returning a product, not going back to a place. Any rule
that decides an answer must be in the model's prompt too, not only in the review rules.

## Extraction

- [Core spans](../../suites/ner/spans-v2/draft.yaml) retain the graded pool except
  np-007, np-008, np-010, np-013 and np-015 (diagnostics) and np-018 (remove). Replace those cases with
  ns-101–103, ns-117, ns-118 and ns-120. Add repeats, aliases, lower case, accents, punctuation, emoji,
  adjacent entities and zero-entity documents.
- Annotate every occurrence in the original text. Use flat, non-overlapping
  `[start,end,label]` triples in Unicode code points, end exclusive. Preserve case,
  accents and internal punctuation. Exclude external possessives, titles and
  generic nouns. Keep model numbers. A company is a named commercial entity,
  a product a named offering. Place names include named sites. Mark people by
  the full name present at each mention. No inferred absent mentions.
- [Domain spans](../../suites/ner/domains-v2/draft.yaml) ask only the specified types.
  Shipping requires the tracking ID, destination and carrier, excluding order
  references and origins. Calendar requires current meeting date, start and
  room, excluding superseded dates and end times. Multilingual spans preserve
  surface inflections. Native reviewers check boundaries separately.
- [Fields](../../suites/typed-extract/fields-v2/draft.yaml) request invoice ID,
  current due date and explicit total due. Preserve ID zeros, normalize dates to
  ISO and compare decimal amounts exactly. Never infer a total from tax or subtotal.
  Absent is JSON null. A missing response key is an error. A model guess cannot
  override a null value. Reuse these layouts for an image-only document split later.

## Pilot review

See the [gold audit](../research/2026-12-27-gold-audit.md) for disputed labels
and replacements. The draft key for diagnostics records the original answer
for analysis only. Exclude these rows from rankings. Keep independent human
review separate from the AI pilot.

## Gold lock

1. Two independent reviewers per item see the blank export, task rules and input
   only. Capture `code, reviewer, answer, confidence, ambiguous, reason`. Record
   code-point spans for NER. Use fluent reviewers for each language.
2. Compare blind decisions before exposing proposed gold or model outputs. Report
   raw agreement and Cohen’s κ for choices, strict pairwise span F1 for NER and
   exact agreement by field. Review omissions as well as extra entities.
3. A third reviewer resolves disagreements with a written rationale. Quarantine
   unresolved cases. Rewrite and re-review any defective item with a new ID.
   Check balance after exclusions. Never tune labels to a model’s misses.
4. Freeze review provenance, source permissions, manifest digest and split. Keep
   variants, translations and near duplicates in one source group. Any post-freeze
   correction produces a new suite hash and a published change log.
