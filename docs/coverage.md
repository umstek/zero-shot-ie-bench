# What the benchmark covers

Made by `bun scripts/coverage.ts` from the catalog, the question sets and the stored results.
Do not edit it by hand. It covers version 2.

A result is one answer to five questions, the five dimensions:

1. **Input:** what does the model get? Text, a picture, sound or video.
2. **Job:** what must it do? Decide, find names, read fields and so on.
3. **Place:** where does it run? In the cloud, on a GPU, or on Seoul, a laptop without a GPU.
4. **Language:** what language is the input in?
5. **Difficulty:** easy, or needing a second step?

## 1. Input

Models with a version 2 result, by what their makers say they take. One model can be in several rows.

| Input | Cloud | GPU | Seoul |
| --- | --- | --- | --- |
| Text | 67 | 63 | 61 |
| Pictures | 27 | 10 | 10 |
| Sound | 5 | 1 | 1 |
| Video | 5 | 5 | 5 |

Every model takes text. These take more:

**Pictures**

- **Cloud:** Bison 1 31B, Clairic, Classify-1, Clef, Clef 2, Clef-flash, Clef-omni, D1.2, D1.3, D1.3-ultra, Decider Flash V1.3, Decider V1.3 27B, Drex Max v2, Gemini Decision 1, Gemini Decision 2, GLiDE, Groundhog 1 26B-A4B, Guardian 1 Decider, HeyGen Decision 1, HeyGen Decision 1 Turbo, Jev 1.13, Jev 1.14, Jev 1.16, Joey 1 2B, Mammoth 1 27B, Microsoft Decision-1.1, nemotron-3.5-rerank-8b, Span-02, SubQ Snap 1.3
- **GPU:** D1 3B, D1-omni 600M, Decision 3.0 Edge 0.6B, Decision 3.0 Flash 8.4B, Decision 3.0 Lite 0.85B, Decision 3.0 Mini 4.5B, Decision 3.0 Nano 2B, Intern-Decision 0.8B, Intern-Decision 2B, Intern-Decision 4B
- **Seoul:** D1 3B, D1-omni 600M, Decision 3.0 Edge 0.6B, Decision 3.0 Flash 8.4B, Decision 3.0 Lite 0.85B, Decision 3.0 Mini 4.5B, Decision 3.0 Nano 2B, Intern-Decision 0.8B, Intern-Decision 2B, Intern-Decision 4B

**Sound**

- **Cloud:** Clef-omni, Gemini Decision 1, Gemini Decision 2, HeyGen Decision 1, HeyGen Decision 1 Turbo
- **GPU:** D1-omni 600M
- **Seoul:** D1-omni 600M

**Video**

- **Cloud:** Clef-omni, Gemini Decision 1, Gemini Decision 2, HeyGen Decision 1, HeyGen Decision 1 Turbo
- **GPU:** Decision 3.0 Edge 0.6B, Decision 3.0 Flash 8.4B, Decision 3.0 Lite 0.85B, Decision 3.0 Mini 4.5B, Decision 3.0 Nano 2B
- **Seoul:** Decision 3.0 Edge 0.6B, Decision 3.0 Flash 8.4B, Decision 3.0 Lite 0.85B, Decision 3.0 Mini 4.5B, Decision 3.0 Nano 2B

## 2. Job

| Job | What it means | Models in the catalog | Tested: Cloud | Tested: GPU | Tested: Seoul |
| --- | --- | --- | --- | --- | --- |
| Decide | pick one of the given answers, with a probability for each | 105 | 41 | 41 | 39 |
| Classify | small models that only match a text to a label | 19 | 9 | 12 | 12 |
| Rerank | search models, used here to rank the labels for a text | 22 | 13 | 5 | 5 |
| Find names | mark people, places, codes and dates in a text | 24 | 12 | 13 | 13 |
| Find relations | link two names, such as a person and their employer | 12 | no questions | no questions | no questions |
| Read fields | fill in named fields, such as an invoice total | 7 | 6 | 0 | 0 |
| Score | give a mark on a scale, such as 1 to 5 | 96 | no questions | no questions | no questions |

**Decide**

- **Cloud:** Bison 1 31B, Celeris 1.1 Decision, Classify-1, Clef, Clef 2, Clef-flash, Clef-omni, D1-ultra, D1.2, D1.3, D1.3-ultra, Decider Flash V1.2, Decider Flash V1.3, Decider V1.2 27B, Decider V1.3 27B, Decisions Fast, Drex Max v2, Elephant-1 9B, Gemini Decision 1, Gemini Decision 2, GLiDE, GPT-6 Luna Decisions, Groundhog 1 26B-A4B, Guardian 1 Decider, HeyGen Decision 1, HeyGen Decision 1 Turbo, Jev 1.13, Jev 1.14, Jev 1.16, Joey 1 2B, Kev 4B, LingDT Decision Fast 1.0, Mammoth 1 27B, Microsoft Decision-1, Microsoft Decision-1.1, Nemotron 3.5 Decision 8B, raven-1, Reflex, Sage2, Solar Decide, Solar Decide Flash, Span-02, SubQ Snap 1.3
- **GPU:** AgentJev 0.6B, arbiter 4B, credence 7.5B, D1 3B, D1-omni 600M, decider 0.8B, decider 2B, decima 321M, decima agent 321M, decima small 122M, decision 0.75B, Decision 2.0 Eos 0.8B, Decision 2.0 Kai 0.6B, Decision 2.0 Lux 9B, Decision 2.0 Nox 4B, Decision 2.0 Sol 2B, Decision 3.0 Edge 0.6B, Decision 3.0 Flash 8.4B, Decision 3.0 Lite 0.85B, Decision 3.0 Mini 4.5B, Decision 3.0 Nano 2B, GLiClass v4 Edge, Intern-Decision 0.8B, Intern-Decision 2B, Intern-Decision 4B, jevk5 4B, JevK5-Lite, K2-Type 0.9B, Kev 0.8B, Laya, Laya multilingual, Laya Router, Laya typed-decisions, Lumma-fev 0.15B, Lumma-fev 0.6B, Lumma-fev 4B, Lumma-fev 9B, MoJev 0.85B, OpenThai 0.8B, snap 2B, Vela 3 Fast, Vela 3.1 Pico 150M, winnow e4b
- **Seoul:** AgentJev 0.6B, arbiter 4B, credence 7.5B, D1 3B, D1-omni 600M, decider 0.8B, decider 2B, decima 321M, decima agent 321M, decima small 122M, decision 0.75B, Decision 2.0 Eos 0.8B, Decision 2.0 Kai 0.6B, Decision 2.0 Nox 4B, Decision 2.0 Sol 2B, Decision 3.0 Edge 0.6B, Decision 3.0 Flash 8.4B, Decision 3.0 Lite 0.85B, Decision 3.0 Mini 4.5B, Decision 3.0 Nano 2B, GLiClass v4 Edge, Intern-Decision 0.8B, Intern-Decision 2B, Intern-Decision 4B, jevk5 4B, JevK5-Lite, K2-Type 0.9B, Kev 0.8B, Laya, Laya multilingual, Laya Router, Laya typed-decisions, Lumma-fev 0.15B, Lumma-fev 0.6B, Lumma-fev 4B, MoJev 0.85B, OpenThai 0.8B, snap 2B, Vela 3 Fast, Vela 3.1 Pico 150M, winnow e4b

**Classify**

- **Cloud:** GLiNER2 Base, GLiNER2 Large, GLiNER2 Multi, GLiNER2 Multi Large, GLiNER2.5-base, GLiNER2.5-Decide, GLiNER2.5-multi, Span-01, Span-01 Lite
- **GPU:** Classify 500M, gliclass-base, gliclass-large, gliclass-modern-base, GLiFormer-base, GLiFormer-large, GLiNER2.5-base, GLiNER2.5-Decide, GLiNER2.5-multi, GLiNER2.5-small, nli deberta-v3-large, nli modernbert-large
- **Seoul:** Classify 500M, gliclass-base, gliclass-large, gliclass-modern-base, GLiFormer-base, GLiFormer-large, GLiNER2.5-base, GLiNER2.5-Decide, GLiNER2.5-multi, GLiNER2.5-small, nli deberta-v3-large, nli modernbert-large

**Rerank**

- **Cloud:** amazon-rerank-v1, cohere-rerank-4-fast, cohere-rerank-4-pro, cohere-rerank-5-fast, cohere-rerank-5-pro, cohere-rerank-v3.5, nemotron-3.5-rerank-8b, qwen3-reranker-0.6b, qwen3-reranker-8b, voyage-rerank-2.5, voyage-rerank-2.5-lite, voyage-rerank-3, voyage-rerank-3-lite
- **GPU:** bge-reranker-v2-m3, GTE-rerank-ModernBERT-base, mxbai-rerank-base-v2, mxbai-rerank-large-v2, nemotron-rerank-1b-v2
- **Seoul:** bge-reranker-v2-m3, GTE-rerank-ModernBERT-base, mxbai-rerank-base-v2, mxbai-rerank-large-v2, nemotron-rerank-1b-v2

**Find names**

- **Cloud:** Clairic, D1.2, GLiNER2 Base, GLiNER2 Large, GLiNER2 Multi, GLiNER2 Multi Large, GLiNER2.5-base, GLiNER2.5-Decide, GLiNER2.5-multi, Inference.net: Schematron V2 Small, Inference.net: Schematron V2 Turbo, Sage2
- **GPU:** GLiFormer-base, GLiFormer-large, GLiNER-MoE Multilingual, GLiNER-relex, GLiNER2.5-base, GLiNER2.5-Decide, GLiNER2.5-multi, GLiNER2.5-small, Indic GLiNER Base, mGLiNERx, Otter Cross, Vela 3 Fast, Vela 3.1 Pico 150M
- **Seoul:** GLiFormer-base, GLiFormer-large, GLiNER-MoE Multilingual, GLiNER-relex, GLiNER2.5-base, GLiNER2.5-Decide, GLiNER2.5-multi, GLiNER2.5-small, Indic GLiNER Base, mGLiNERx, Otter Cross, Vela 3 Fast, Vela 3.1 Pico 150M

**Read fields**

- **Cloud:** Clairic, D1.2, Inference.net: Schematron V2 Small, Inference.net: Schematron V2 Turbo, Sage2, ScaleDown: Extract
- **GPU:** none
- **Seoul:** none

## 3. Place

- **Cloud:** 67 models.
- **GPU (NVIDIA L4):** 63 models. This includes every model that ran on Seoul.
- **Seoul (laptop, no GPU):** 61 models.
- **Tested on the GPU only:** Decision 2.0 Lux 9B, Lumma-fev 9B

## 4 and 5. Language and difficulty: the questions

The last three columns count deployments with a result. The same model from two providers counts twice.

| Set | What it asks | Input | Questions | Languages | Cloud | GPU | Seoul |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `decision/audio-v2` | Sounds, music, speech, and which language is spoken | Sound | 39 | en | 5 | 1 | 1 |
| `decision/contrast-v2` | Pairs of texts that differ by a few words | Text | 28 | en | 66 | 61 | 59 |
| `decision/hard-v2` | Sarcasm, misleading topics and short policies | Text | 48 | en | 66 | 61 | 59 |
| `decision/image-hard-v2` | Pictures that need a second step, such as reading a clock | Pictures | 24 | en | 27 | 10 | 10 |
| `decision/image-v2` | Easy pictures and photos | Pictures | 24 | en | 27 | 10 | 10 |
| `decision/languages-v2` | Texts in other languages: what they say, and which language it is | Text | 35 | 22 | 66 | 61 | 59 |
| `decision/mixed-v2` | Mood and topic of short texts | Text | 48 | en | 66 | 61 | 59 |
| `decision/speech-languages-v2` | One clip in each of nine languages: which language, what it says | Sound | 18 | 9 | 5 | 1 | 1 |
| `decision/video-v2` | Short clips, some of which also need the sound | Video | 20 | en | 5 | 5 | 5 |
| `ner/records-v2` | Delivery and meeting details | Text | 22 | en | 12 | 13 | 13 |
| `ner/spans-v2` | People, companies, products and places | Text | 30 | en | 12 | 13 | 13 |
| `typed-extract/fields-v2` | Invoice number, due date and total | Text | 8 | en | 6 | — | — |

## What is missing

**No questions yet**

- **Scores on a scale.** 96 models say they can do it, and nothing tests it.
- **Relations.** 12 models say they can do it, and nothing tests it.
- **Reading fields from a picture**, such as a photo of an invoice.
- **Finding names in other languages.** Only drafts exist.
- **Harder sound and harder video.** Only pictures have a harder set.
- **Long texts.** Every text is short.
- **"None of these".** No set asks whether a model can say that no answer fits.

**Questions exist, but were not asked everywhere**

- A dash in the table above is a set that never ran in that place.

**Models never tested in version 2:** 41 deployments. Most are the same model from another
provider, and need a key we do not have. Models with no version 2 result from any provider:
Bailian Decision, BART Large MNLI, BGE Reranker Base v2, Clairic Flash, D1.2 Ultra, Decider 1.1, Djev, Extract-it, GLiREL, Jina Reranker v3.5, Kai, Mo, Mo 2.1, mxbai-rerank-v3.1-listwise, mxbai-rerank-v4, Nimble v4.1 Max, Prism, ReLiK, Snowflake Decision, TypeLLM, TypeLLM thinking.
