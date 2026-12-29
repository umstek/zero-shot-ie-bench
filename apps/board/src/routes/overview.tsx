import { Link } from "@tanstack/react-router";
import { useBoardData } from "../queries/data";

interface SystemType {
  key: string;
  title: string;
  /** catalog track ids that put a model in this group */
  tracks: string[];
  what: string;
  example: string;
  how: string;
  families: string;
}

const SYSTEM_TYPES: SystemType[] = [
  {
    key: "decision",
    title: "Decision models",
    tracks: ["decision", "score"],
    what: "Small and mid-size language models trained to answer one structured question. They pick one option, give a yes/no, or score text against a rubric. Instead of free text they return a probability for every allowed answer.",
    example:
      "“Is this review positive, negative, or mixed?” returns positive 0.91, mixed 0.07, negative 0.02.",
    how: "Choice questions about sentiment, topic and short policies. A separate set asks about texts in nine languages. We score accuracy and, where a model reports probabilities, Brier and ECE for whether they are trustworthy.",
    families:
      "Jev, SubQ Snap, Mo, Bailian, Nimble, meraGPT Decider, Kai, Djev, Snowflake Decision, Decider, D1, Solar Decide, Laya, Lumma, Decision 2.0 / D3, Vela, GLiClass v4, TypeLLM, Clef, Gemini Decision, Mammoth, Joey, Bison, Groundhog, Nemotron Decision, HeyGen Decision, Sage, Celeris, ScaleDown, LingDT, raven-1, Parallel…",
  },
  {
    key: "classify",
    title: "Zero-shot classifiers",
    tracks: ["classify"],
    what: "Encoder models, much smaller than LLMs, that check how well the text matches each candidate label. NLI models test whether “this text is about {label}” follows from the text. GLiClass-style models score every label in a single pass.",
    example:
      "Text: “My card was charged twice.” Labels: billing, shipping, login. Answer: billing.",
    how: "The same choice questions as the decision models. The highest-scoring label is the answer, so accuracy can be compared directly.",
    families:
      "BART MNLI, NLI DeBERTa-v3 / ModernBERT, Classify 500M, GLiClass, GLiNER2, GLiNER2.5, GLiFormer",
  },
  {
    key: "rerank",
    title: "Rerankers",
    tracks: ["rerank"],
    what: "Cross-encoders built for search. Given a query and a list of documents, they score how relevant each document is so the best results come first. Retrieval and RAG pipelines use them as a second stage.",
    example:
      "Query: “refund policy”. They rank the FAQ entry on returns above the one on shipping times.",
    how: "Used as classifiers: the text is the query and each label, with its description, is a document. The top-ranked label is the answer, and a softmax over the scores gives probabilities.",
    families:
      "Jina Reranker, Cohere Rerank, Voyage Rerank, BGE reranker, mxbai-rerank, GTE reranker, Amazon Rerank, Nemotron Rerank, Qwen3 Reranker",
  },
  {
    key: "ner",
    title: "NER & relation extractors",
    tracks: ["ner", "relation"],
    what: "Named-entity recognition (NER) finds and labels exact spans of text, such as people, places, drugs, or invoice numbers, for any entity types you name at run time. Relation extraction then links pairs of entities, for example person → works at → company.",
    example:
      "“Dr. Silva prescribed 20 mg atorvastatin in Kandy” gives person: Dr. Silva, dosage: 20 mg, drug: atorvastatin, location: Kandy.",
    how: "Short texts with people, companies, products and places. Strict micro-F1 needs exact span boundaries and labels, while partial F1 also credits overlapping spans. Results are under each place on the front page.",
    families:
      "Extract-it, GLiNER2, GLiNER2.5, GLiNER-relex, Indic GLiNER, GLiNER-MoE, mGLiNERx, Otter, Vela, GLiFormer, GLiREL, ReLiK",
  },
  {
    key: "typed-extract",
    title: "Typed extraction",
    tracks: ["typed-extract"],
    what: "These models read named fields from a document and can return supporting spans or a probability that a value is absent.",
    example: "From “Invoice INV-594, total 20 USD”, return INV-594 as text and 20 as a number.",
    how: "Short invoices, one point per field. A field the document leaves out must come back empty. You can also try your own fields in the browser.",
    families: "Clairic, Clairic Flash, Schematron, ScaleDown Extract",
  },
];

const MODALITIES = [
  { key: "text", label: "Text" },
  { key: "image", label: "Image" },
  { key: "audio", label: "Audio" },
  { key: "video", label: "Video" },
] as const;

const GLOSSARY: [string, string][] = [
  [
    "Zero-shot",
    "The task is described only at inference time, through labels, descriptions, or an entity schema. The model sees no training examples for it.",
  ],
  [
    "Hosted vs. local",
    "Hosted means a paid API endpoint (OpenRouter, Workers AI, vendor APIs). Local means open weights running on our own CPU or GPU machine through a runner.",
  ],
  [
    "Deployment",
    "One way to run a model: a specific provider endpoint or a specific local runtime. The same model can have several deployments with different speed and cost.",
  ],
  [
    "Accuracy",
    "Share of choice questions answered correctly. This is the main metric for decision models, classifiers, and rerankers used as classifiers.",
  ],
  [
    "Brier / ECE",
    "Calibration metrics. They measure whether a model that says 90% is right about 90% of the time. Lower is better.",
  ],
  [
    "Strict / partial F1",
    "NER span scores. Strict needs exact boundaries and the right label; partial also credits overlapping spans with the right label.",
  ],
  [
    "p50 / p95 latency",
    "Median and 95th-percentile time per item. For local runs this is the runner's measured compute time, and for hosted runs it is client-side wall time.",
  ],
  [
    "ZDR",
    "Zero data retention means prompts and outputs are discarded after processing. Unknown includes routes that depend on account settings.",
  ],
];

export function OverviewPage() {
  const { deployments, runs } = useBoardData();

  const modelCount = new Set(deployments.map((d) => d.model_id)).size;
  const familyCount = new Set(deployments.map((d) => d.family)).size;
  const hostedCount = deployments.filter((d) => d.kind === "hosted").length;
  const providerCount = new Set(deployments.flatMap((d) => (d.provider ? [d.provider] : []))).size;
  const localCount = deployments.length - hostedCount;

  // unique models per claimed track / modality (deployments share a model's claims)
  const models = new Map(deployments.map((d) => [d.model_id, d.claims]));
  const countByTrack = (tracks: string[]) =>
    [...models.values()].filter((c) => c.tracks.some((t) => tracks.includes(t))).length;
  const countByModality = (modality: string) =>
    [...models.values()].filter((c) => c.modalities.includes(modality)).length;

  return (
    <section>
      <header className="page-head">
        <h1>About this benchmark</h1>
        <p>
          <code>zsib</code> (<code>zero-shot-ie-bench</code>) is an open, reproducible benchmark
          comparing hosted APIs and local on-device models on zero-shot text classification, typed
          decisions, reranking, and named-entity recognition (NER) — with no task-specific
          fine-tuning.
        </p>

        <div className="overview-stats">
          <div className="stat-box">
            <span className="stat-value">{modelCount}</span>
            <span className="stat-label muted">Models</span>
          </div>
          <div className="stat-box">
            <span className="stat-value">{deployments.length}</span>
            <span className="stat-label muted">
              Deployments ({hostedCount} hosted across {providerCount} providers · {localCount}{" "}
              local)
            </span>
          </div>
          <div className="stat-box">
            <span className="stat-value">{familyCount}</span>
            <span className="stat-label muted">Model families</span>
          </div>
          <div className="stat-box">
            <span className="stat-value">{runs.length}</span>
            <span className="stat-label muted">Measured runs</span>
          </div>
        </div>

        <div className="overview-actions">
          <Link to="/" className="btn btn-primary">
            See the results →
          </Link>
          <a href="/try/" className="btn">
            <svg
              width="16"
              height="16"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
              aria-hidden="true"
            >
              <polygon points="6 3 20 12 6 21 6 3" />
            </svg>
            Try in Browser
          </a>
          <a
            href="https://github.com/umstek/zero-shot-ie-bench"
            className="btn"
            target="_blank"
            rel="noreferrer"
          >
            <svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
              <path d="M12 0C5.37 0 0 5.37 0 12c0 5.31 3.435 9.795 8.205 11.385.6.105.825-.255.825-.57 0-.285-.015-1.23-.015-2.235-3.015.555-3.795-.735-4.035-1.41-.135-.345-.72-1.41-1.23-1.695-.42-.225-1.02-.78-.015-.795.945-.015 1.62.87 1.845 1.23 1.08 1.815 2.805 1.305 3.495.99.105-.78.42-1.305.765-1.605-2.67-.3-5.46-1.335-5.46-5.925 0-1.305.465-2.385 1.23-3.225-.12-.3-.54-1.53.12-3.18 0 0 1.005-.315 3.3 1.23.96-.27 1.98-.405 3-.405s2.04.135 3 .405c2.295-1.56 3.3-1.23 3.3-1.23.66 1.65.24 2.88.12 3.18.765.84 1.23 1.905 1.23 3.225 0 4.605-2.805 5.625-5.475 5.925.435.375.81 1.095.81 2.22 0 1.605-.015 2.895-.015 3.3 0 .315.225.69.825.57A12.02 12.02 0 0 0 24 12c0-6.63-5.37-12-12-12z" />
            </svg>
            GitHub
          </a>
        </div>
      </header>

      <article className="card">
        <h2>What is zero-shot IE &amp; decision benchmarking?</h2>
        <p>
          Zero-shot information extraction and decision systems classify text into arbitrary labels,
          pick structured answers, rerank candidates, or extract entity spans from a schema provided
          at inference time — without training or fine-tuning on task data.
        </p>
        <p className="muted">
          Labels and schemas are supplied at run time. Nothing is retrained between tasks, so the
          same model can sort support tickets today and triage medical notes tomorrow.
        </p>
      </article>

      <article className="card" id="what-we-cover">
        <h2>What kinds of models we cover</h2>
        <p className="muted">
          Every system in the catalog falls into one or more of these groups. Counts are unique
          models that claim the task; a model can belong to more than one group.
        </p>
        <div className="overview-grid">
          {SYSTEM_TYPES.map((t) => (
            <div key={t.key} className="guide-card type-card">
              <strong>
                {t.title} <span className="type-count">{countByTrack(t.tracks)}</span>
              </strong>
              <span>{t.what}</span>
              <span className="muted">
                <em>Example:</em> {t.example}
              </span>
              <span className="muted">
                <em>How we bench it:</em> {t.how}
              </span>
              <span className="muted">
                <em>Families:</em> {t.families}
              </span>
            </div>
          ))}
        </div>

        <h3 className="overview-subhead">Input modalities</h3>
        <p className="muted">
          A modality is the kind of input a model can read. Every model reads text, and some also
          accept images, audio, or video. <strong>Most questions are text.</strong> Version 2 also
          has small sets of pictures, sounds and clips, and the <Link to="/">results page</Link>{" "}
          shows which models have been tested on them. The counts here are what the vendors claim.
        </p>
        <div className="overview-stats">
          {MODALITIES.map((m) => (
            <div key={m.key} className="stat-box">
              <span className="stat-value">{countByModality(m.key)}</span>
              <span className="stat-label muted">
                {m.label}
                {m.key === "text" ? " (benchmarked)" : " (claimed, partly tested)"}
              </span>
            </div>
          ))}
        </div>

        <h3 className="overview-subhead">Glossary</h3>
        <dl className="glossary">
          {GLOSSARY.map(([term, def]) => (
            <div key={term}>
              <dt>{term}</dt>
              <dd className="muted">{def}</dd>
            </div>
          ))}
        </dl>
      </article>

      <article className="card">
        <h2>How to use this site</h2>
        <div className="overview-grid">
          <Link to="/" className="guide-card">
            <strong>Version 2 results</strong>
            <span className="muted">
              The current benchmark. Accuracy, speed and price for cloud models, a GPU and a laptop,
              plus name-finding and invoice fields.
            </span>
          </Link>
          <Link to="/v1" className="guide-card">
            <strong>Version 1</strong>
            <span className="muted">
              The first benchmark: picks, a filterable explorer, charts, and results in nine
              languages.
            </span>
          </Link>
          <a href="/try/" className="guide-card">
            <strong>Try it</strong>
            <span className="muted">
              Browser-only BYOK playground for testing hosted models with your own API keys (keys
              stay in browser memory only).
            </span>
          </a>
        </div>
      </article>

      <article className="card">
        <h2>Methodology at a glance</h2>
        <ul className="overview-list">
          <li>
            <strong>Versioned questions:</strong> Every question set has a version and a SHA-256
            hash, so an edit never rewrites past results. The first version, with nine languages, is
            under <Link to="/v1">Version 1</Link>.
          </li>
          <li>
            <strong>Append-only run history:</strong> Every run in <code>runs/</code> is immutable
            (CI-enforced); rebenching records model drift over time instead of overwriting past
            measurements.
          </li>
          <li>
            <strong>Truthful latency &amp; cost:</strong> Local runs report the model’s own time (
            <code>compute_ms</code>). Their hardware cost is not worked out yet, so they show no
            price. Hosted runs report client-side latency and the cost the provider charged.
          </li>
          <li>
            <strong>Zero Data Retention (ZDR):</strong> The <Link to="/v1/explore">Explorer</Link>{" "}
            shows the catalog assessment for each route. Check your account settings before sending
            sensitive data.
          </li>
        </ul>
        <p className="muted overview-doc-links">
          Docs on GitHub:{" "}
          <a
            href="https://github.com/umstek/zero-shot-ie-bench/blob/main/docs/methodology.md"
            target="_blank"
            rel="noreferrer"
          >
            methodology
          </a>{" "}
          ·{" "}
          <a
            href="https://github.com/umstek/zero-shot-ie-bench/blob/main/docs/adding-a-model.md"
            target="_blank"
            rel="noreferrer"
          >
            adding a model
          </a>{" "}
          ·{" "}
          <a
            href="https://github.com/umstek/zero-shot-ie-bench/blob/main/CHANGELOG.md"
            target="_blank"
            rel="noreferrer"
          >
            changelog
          </a>
        </p>
      </article>
    </section>
  );
}
