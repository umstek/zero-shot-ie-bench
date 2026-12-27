# Media acquisition and controls

**Live.** `decision/image-v2`, `decision/audio-v2` and `decision/video-v2` hold the
files one person voted on. Each suite's `review.json` lists the votes, including the few that
differed and what the file itself showed. The pictures turned out too easy: most models got
every one right. `decision/image-hard-v2` needs a second step after reading the picture and
spreads the models out. `uv run scripts/media-v2.py <dir>` draws the pictures, sounds
and clips from code. `bun scripts/media-v2-ai.ts <dir>` makes the voices, music and photos
with hosted models, for about $0.25. `bun scripts/media-suites.ts` builds the suites. The rest of
this page is the original plan. It has not all been done: there are no control runs yet.

[Paired briefs and proposed keys](../../suites/decision/media-v2/draft.yaml) specify
what to produce. Approved files are in each suite’s `assets/`, in plain git. Generate from owned shapes, synthetic records,
original sounds and consented or redistribution-cleared speech. Track license, source,
consent, generation tool, version and seed. Strip identifying metadata.

| Independent pool | Production recipe | Required check |
|---|---|---|
| Image | PNG, sRGB, 960×640. Fixed type, axis and checkboxes within a pair. | Readable at delivered resolution. Reverse positions across unrelated pairs. Include a prompt-only baseline. |
| Speech | Mono PCM WAV at 16 kHz. Render A and B with the same speaker, gain and room. Record both voices for sp-04. | Verify transcript and final intended answer by ear. Run transcript-only as a separate language control. |
| Environmental sound | Mono PCM WAV at 16 kHz. Match duration and loudness. No spoken cues. | Listen for clipping, counts, order and overlap. Include silent and swapped clips. |
| Silent video | H.264 MP4, 640×480, 24 fps, four seconds, no audio stream. Match opening and ending scenes where possible. | Check decoded frame times. Compare middle frame, reversed order and original separately. Give vi-04 no blank padding. |
| Audiovisual | Four-second MP4 with AAC. Cross both visual variants with both sounds. Split av-02 scenes at two seconds. Center short flashes on the specified instants. | Verify sync after encoding. Run visual-only and sound-only controls. Each isolated input supports both answers equally. |

**Delivery.** In each new item pin opaque asset ID, relative path, byte digest,
MIME, dimensions or sample rate, duration and source group. Reject traversal,
missing LFS content, digest mismatches, incompatible formats and size violations
before billing. Hash the asset reference in the suite. Pin any transcode as its
own rendition. Do not fetch live URLs during scoring.

**Dispatch.** Add typed media references to `packages/schema/src/suite.ts` and
runner protocol schemas, regenerate JSON and Python bindings, and test round trips.
Use the [provider contracts](../research/2026-12-27-benchmark-v2.md) for the actual
endpoint. Start with Snap for images and Clef Omni for audio/video subject to
access and preflight. A deployment must accept both the task and the modality.
Test a known A/B pair on the exact adapter. Inspect a mock request for nonempty
bytes, MIME and order. Fail closed if any asset is dropped or truncated.
Separate requests by full state including media. No silent OCR, ASR or frame fallback.

**Administration.** Send only media, prompt and ordered choices. Keep transcripts,
briefs, semantic filenames and IDs out of prompts. Separate pair members in a
seeded shuffled order with fresh state. Reviewers answer from decoded assets alone.
Tag controls as separate conditions with their own costs. Unsupported controls are
missing. A provider that cannot isolate the modality gets no score for that condition.

**Report.** Show item accuracy, fraction of groups entirely correct and change
relative to each supported control on shared cases. Split by skill and modality.
Use the same procedure on a later independent recording/layout batch before
claiming robustness. Keep native audio, speech transcripts and OCR pipelines on
separate rows.
