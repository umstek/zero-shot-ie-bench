# Gold audit · 2026-12-27

This started as an AI review of the public pilot. Human signoff followed for both cores. I had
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
| mp-015 | Superseded by the human review. Proposed negative. On-time arrival meets a baseline. The contrast emphasizes an incomplete order without praising the delivery. |
| mp-017, mp-024 | Keep negative. The unwanted meeting and failed assembly contradict the apparent praise. |
| mp-033, mp-040 | Keep business for a share price movement and politics for a legislative debate. The industry or team supplies context. |
| np-009, np-010 | Keep Starlink as the product, excluding the generic noun. Superseded for np-010 by the human review. Proposed: keep the lexical apostrophe and s in the restaurant brand. Exclude a person's possessive ending. |
| np-014, np-015 | Keep Amazon as a company in Seattle. The rainforest is a separate reference. Keep Marie Curie as the proposed mention of np-015, but see the human review. |
| ct-03b | Keep positive. Successful startup supports the praise. The paired failure reverses it. |
| mp-036, mp-044, mp-046 | Both passes preferred business over v1's technology, sports and technology respectively. Sellouts, partnerships and comparative sales are commercial events. Preserve v1 and exclude these rows from the core. |
| mp-041 | Both preferred politics for national policy. Keep diagnostic because a bare topic request also permits a technology reading. |
| np-007, np-008 | Company versus service and inclusion of a generic series descriptor remain disputed. Keep diagnostic. |

## Human review

One human reviewer, reading English and Sinhala, voted blind after the AI passes.
The votes stay as cast. Disagreements were then discussed with the proposed answers visible.

| Item | Finding and disposition |
|---|---|
| np-013, np-015, ns-108 | The reviewer marked the full description of the place or person meant. The rules never said how to treat a name inside a description. Move np-013 and np-015 to diagnostics, remove ns-108 and replace them with ns-117, ns-118 and ns-119. |
| mp-015 | The verdict depends on what share was missing and how urgently it was needed. The text gives neither. Move to diagnostics and replace with mx-118. |
| np-010 | Only brand knowledge settles the possessive ending. Move to diagnostics and replace with ns-120. |
| mx-111, np-009, np-011, ns-103, ns-112, ns-113 | The reviewer first answered differently, then accepted the proposed answer. |
| loc-07 | The Sinhala product name is also a common noun, so the sentence did not read naturally. Replace with loc-10. |
| mp-036, mp-046, mp-047 | The reviewer also disagreed with the v1 labels. They stay outside the core. |

Every replacement matched in later blind rounds.

A Google model then answered both cores blind through the Antigravity CLI. It
matched every label and called none ambiguous. It is outside the Claude family,
so it is less likely to share its errors.

The signed votes are the human's and Opus's. The human also ruled on their own six
differing answers after seeing the proposed ones, so those rulings are not
independent. Only this one person has reviewed the cores.

The hard, contrast and field suites were signed later the same day. The second vote
was Codex's on the hard suite and Opus's on the other two. The person first answered
hd-07, hd-11, ct-05a and doc-02 differently, then accepted the proposed answers once
the texts were explained. The language, domain and media drafts remain unsigned.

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
