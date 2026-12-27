# Gold audit · 2026-12-27

This is an AI review of the public pilot. Human signoff remains open. I had
seen earlier results. To check for anchoring, I compared my reading with
separate tool-free Claude Opus 5.6 and Sonnet 5.6 sessions. Each received
the rules and independently shuffled, unmarked inputs without IDs, keys or
predictions. I converted verbatim spans to Unicode code point offsets in
mention order. Both models come from the same family and can share errors.

## Decisions before rescoring

| Item | Finding and disposition |
|---|---|
| mp-047 | Both annotators flagged the broadcast angle. Reach of a stream is outside the sports rule. Move to diagnostics. Replace with a chess result under mx-117. |
| ns-111 | The original sentence left Tern's type and the second Shah unclear. Replace with ns-116, which introduces a software firm and repeats the employee's surname. |
| mp-015 | Keep negative. On-time arrival meets a baseline. The contrast emphasizes an incomplete order without praising the delivery. |
| mp-017, mp-024 | Keep negative. The unwanted meeting and failed assembly contradict the apparent praise. |
| mp-033, mp-040 | Keep business for a share price movement and politics for a legislative debate. The industry or team supplies context. |
| np-009, np-010 | Keep Starlink as the product, excluding the generic noun. Keep the lexical apostrophe and s in the restaurant brand. Exclude a person's possessive ending. |
| np-014, np-015 | Keep Amazon as a company in Seattle. The rainforest is a separate reference. Annotate Marie Curie because she is named even though her granddaughter was hired. |
| ct-03b | Keep positive. Successful startup supports the praise. The paired failure reverses it. |
| mp-036, mp-044, mp-046 | Both passes preferred business over v1's technology, sports and technology respectively. Sellouts, partnerships and comparative sales are commercial events. Preserve v1 and exclude these rows from the core. |
| mp-041 | Both preferred politics for national policy. Keep diagnostic because a bare topic request also permits a technology reading. |
| np-007, np-008 | Company versus service and inclusion of a generic series descriptor remain disputed. Keep diagnostic. |

## Cross-check

Both replacements received fresh blind annotations. On the revised cores
the two passes agreed with the proposed choices and every labeled span
(choice κ = 1, strict pairwise span F1 = 1). Agreement includes cases
flagged for ambiguity above. Local sentiment, contrasts, shipping, calendar,
multilingual mentions and invoice values also matched. Native review is
pending. The parallel v1 sentiment labels remain consistent across translations.

The media review covered the briefs and answer order only. Specify both
speakers' lines in sp-04 and ask for a comparison in vi-06. Verify the
actual stimuli after rendering, especially the two-second transition in av-02.
No media score follows from a script or storyboard.

Use the [offline workflow](../plan/06-benchmark-v2.md) for human review.
Keep all ballots separate from blind packets. Archive old predictions by
their original IDs. Only new IDs require new pilot answers when the remaining
requests and checkpoints are identical.
