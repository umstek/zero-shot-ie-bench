// Plain explanations of the hard words. The tables and the About page share them.

export const WORDS = {
  "zero-shot": [
    "Zero-shot",
    "The model only gets a description of the task. It sees no training examples for it.",
  ],
  cloud: [
    "Cloud",
    "The model runs on a company’s servers. You send your text there and pay per use.",
  ],
  selfHost: [
    "Self-hosting",
    "You download the model and run it on your own computer or server. Your text stays with you.",
  ],
  deployment: [
    "Deployment",
    "One way to run a model: one provider, or one program on your own machine. The same model can have several, with different speed and price.",
  ],
  right: [
    "Right answers",
    "How many questions the model answered correctly, out of all it was asked.",
  ],
  accuracy: ["Accuracy", "The share of questions answered correctly. 90% means 9 of every 10."],
  main: ["Main questions", "Say if a text is positive or negative, or what it is about."],
  harder: [
    "Harder questions",
    "Sarcasm, misleading topics, and short policies the model must apply.",
  ],
  pairs: [
    "Pairs",
    "Two texts that differ by only a few words. A pair counts only when both answers are right.",
  ],
  typical: [
    "Typical time (p50)",
    "Half of the answers came faster than this and half came slower. Also called p50 or the median.",
  ],
  slow: [
    "Slow time (p95)",
    "95 of every 100 answers came faster than this. It shows how bad a slow moment is. Also called p95.",
  ],
  price: [
    "Price per 1,000",
    "What 1,000 questions of this kind cost, from the amount the provider really charged us. A dash means no charge was reported.",
  ],
  memory: [
    "Memory needed",
    "Free memory the model needs to run: graphics memory on a GPU, normal memory on a laptop. A dash means we have no figure.",
  ],
  ner: [
    "NER",
    "Named-entity recognition: finding names in a text and saying what each one is, such as a person or a city.",
  ],
  precision: ["Precision", "Of the names the model gave, how many were right?"],
  recall: ["Recall", "Of all the names in the texts, how many did the model find?"],
  f1: [
    "Strict F1",
    "One score that joins precision and recall. It is high only when both are high. “Strict” means a name counts only with the right label and exactly the right start and end.",
  ],
  overlap: [
    "Partial F1",
    "Like strict F1, but a name also counts when the model found only part of it, with the right label.",
  ],
  whole: [
    "Whole texts right",
    "How many texts had every name or field right, with nothing missing and nothing extra.",
  ],
  fields: ["Fields right", "One point for each invoice number, due date and total that is right."],
  stated: ["Stated fields", "Fields that are in the document. The model must read them correctly."],
  absent: [
    "Missing fields",
    "Fields the document leaves out on purpose. The right answer is to leave them empty.",
  ],
  easyPictures: ["Easy pictures", "The answer can be seen at once, such as a word on a sign."],
  hardPictures: [
    "Harder pictures",
    "The model needs a second step, like following a line, reading a clock or adding up an order.",
  ],
  which: ["Which language", "The model hears a clip and names its language."],
  says: [
    "What it says",
    "The model hears a clip in another language and answers a question about it.",
  ],
  tradeoff: [
    "Best trade-offs",
    "Models on this line are the ones to look at: no other model is both faster (or cheaper) and at least as good. Also called the Pareto line.",
  ],
  lead: [
    "Clear or small lead",
    "A lead is clear when a model gets at least 6 more questions or texts right than the next one. Smaller leads can be luck, because the sets are small.",
  ],
  reranker: [
    "Reranker",
    "A model made for search. It scores how well a text fits each label, and never sees the question itself.",
  ],
  calibration: [
    "Brier / ECE",
    "They check if a model’s confidence can be trusted: when it says 90% sure, is it right about 90% of the time? Lower is better.",
  ],
  zdr: [
    "No data kept (ZDR)",
    "Zero data retention: the provider deletes your text after answering. Models with an unknown policy are left out of this filter.",
  ],
  openWeights: ["Open weights", "Anyone can download the model and run it themselves."],
  where: [
    "Where",
    "The place the model ran: the cloud, an NVIDIA L4 GPU, or a laptop without a GPU.",
  ],
  provider: [
    "Provider or program",
    "The company that answers, or the program that runs the model.",
  ],
  date: ["Run date", "The day we asked the questions. Cloud models can change after that."],
  rank: [
    "Place",
    "Where the model stands among all models tested on this job in the same place. Equal scores share a place.",
  ],
} as const satisfies Record<string, readonly [name: string, meaning: string]>;

export type WordId = keyof typeof WORDS;
