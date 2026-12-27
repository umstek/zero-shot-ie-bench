// The described wording every v2 choice question is asked with. One text per
// label set, fixed before any model was scored on it and never tuned per model.
// The label descriptions restate docs/plan/blind-rules.md, which the reviewers used.
const WORDINGS = [
  {
    instructions: "What is the overall sentiment of this text?",
    criteria: {
      positive: "The speaker's overall evaluation is positive",
      negative: "The speaker's overall evaluation is negative",
      neutral: "An objective fact, or balanced evidence without a clear stance",
    },
  },
  {
    instructions: "What is the main topic of this text?",
    criteria: {
      technology: "Engineering, software, hardware and technical changes",
      business: "Companies, market outcomes and deals",
      sports: "Athletic performance, competitions and their rules",
      politics: "Government, public policy and votes",
    },
  },
] as const;

// The hard-v2 pool states every rule its reviewers were given, because a rule only
// the reviewers know is an unfair question. Fixed before any model was scored on it.
const FULL_WORDINGS = [
  {
    instructions:
      "What is the speaker's overall evaluation? Read sarcasm and negation the way the speaker means them.",
    criteria: {
      positive: "The speaker's overall evaluation is positive",
      negative: "The speaker's overall evaluation is negative",
      neutral:
        "Only objective facts, a quoted rating on its own, or balanced evidence without a clear stance",
    },
  },
  {
    instructions: "What is the main reported event about?",
    criteria: {
      technology: "Engineering changes",
      business: "Market outcomes and deals",
      sports: "Athletic performance and competition rules",
      politics: "Public policy and votes",
    },
  },
  {
    instructions:
      "What does the policy say to do in this case? Apply only the policy as written, and assume nothing the case does not say.",
    criteria: {
      approve: "The policy allows it",
      deny: "The policy refuses it",
      escalate: "The policy passes it to someone else to decide",
    },
  },
] as const;

/** The described question for a label set, options kept in the item's own order. */
export function describedQuestion(options: readonly string[], full = false) {
  const wording = (full ? FULL_WORDINGS : WORDINGS).find(
    (w) => Object.keys(w.criteria).sort().join() === [...options].sort().join(),
  );
  if (!wording) throw new Error(`no described wording for ${options.join(", ")}`);
  const criteria: Record<string, string> = wording.criteria;
  return {
    type: "choice" as const,
    options: [...options],
    instructions: wording.instructions as string,
    criteria: Object.fromEntries(options.map((o) => [o, criteria[o] as string])),
  };
}

/**
 * The question a model is asked for a suite item. The signed v2 items hold only
 * labels, so the wording is added here; every other suite is asked as written.
 */
export function askedQuestion<Q extends { type: string; options?: string[] | null }>(
  suiteId: string,
  question: Q,
): Q {
  if (suiteId !== "decision/mixed-v2" || question.type !== "choice" || !question.options)
    return question;
  return { ...question, ...describedQuestion(question.options) };
}
