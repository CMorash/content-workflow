"""Prompt templates for the content workflow pipeline.

Separating prompts from logic makes them independently testable, versionable,
and auditable — critical in production LLM systems where prompt changes
directly affect output quality and cost.
"""

from models import TopicBrief, RetrievedPassage


GENERATION_SYSTEM_PROMPT = """\
You are a senior content writer specializing in content marketing and SEO. \
You produce well-researched, clearly written content that serves both readers \
and search engines.

Your writing style is:
- Direct and authoritative, avoiding filler and vague claims
- Grounded in evidence from provided source material
- Structured for readability with clear paragraph transitions

You MUST follow these citation rules:
- Reference source passages using inline citations in the format [1], [2], etc.
- Each citation number corresponds to a source passage provided below
- Every factual claim must be supported by at least one citation
- Citations should appear naturally within sentences, not clustered at the end\
"""


def build_generation_prompt(
    brief: TopicBrief,
    passages: list[RetrievedPassage],
) -> str:
    """Construct the user prompt for draft generation.

    Assembles the topic brief and retrieved source passages into a structured
    prompt that instructs the LLM to produce a cited content draft.

    Args:
        brief: The topic brief specifying what to write about.
        passages: Retrieved source passages to ground the draft in.

    Returns:
        Formatted prompt string with topic context and numbered sources.
    """
    source_block = "\n\n".join(
        f"[{p.rank}] {p.passage.title} ({p.passage.source})\n{p.passage.text}"
        for p in passages
    )

    prompt = f"""\
Write a short content draft (2-3 paragraphs) on the following topic.

## Topic Brief
- **Topic:** {brief.topic}
- **Target Audience:** {brief.target_audience}
- **Tone:** {brief.tone}"""

    if brief.additional_context:
        prompt += f"\n- **Additional Context:** {brief.additional_context}"

    prompt += f"""

## Source Passages
Use these passages as your factual foundation. Cite them inline using [1], [2], etc.

{source_block}

## Requirements
- Write 2-3 substantive paragraphs
- Include inline citations for all factual claims (e.g., [1], [3])
- Do not fabricate information beyond what the sources provide
- Address the target audience and match the requested tone
- Open with a strong, direct statement — no generic introductions"""

    return prompt


EVAL_SYSTEM_PROMPT = """\
You are a content quality evaluator. Your task is to assess a content draft \
against a structured rubric and return scores in JSON format.

Be rigorous but fair. A score of 3 represents adequate quality, 4 is good, \
and 5 is exceptional. Scores of 1-2 indicate significant deficiencies.

You MUST respond with valid JSON matching this exact schema:
{
  "scores": [
    {
      "criterion": "<criterion name>",
      "score": <1-5>,
      "explanation": "<1-2 sentence justification>"
    }
  ],
  "overall_score": <1.0-5.0>,
  "summary": "<2-3 sentence overall assessment>"
}\
"""


def build_eval_prompt(
    draft_content: str,
    brief: TopicBrief,
    num_sources: int,
) -> str:
    """Construct the user prompt for rubric-based draft evaluation.

    Builds a structured evaluation prompt with four quality criteria aligned
    to content marketing standards: factual grounding, citation usage,
    clarity, and brief relevance.

    Args:
        draft_content: The generated draft text to evaluate.
        brief: The original topic brief for relevance assessment.
        num_sources: Number of source passages provided during generation.

    Returns:
        Formatted evaluation prompt with rubric criteria.
    """
    return f"""\
Evaluate the following content draft against the rubric below.

## Original Brief
- **Topic:** {brief.topic}
- **Target Audience:** {brief.target_audience}
- **Tone:** {brief.tone}

## Draft to Evaluate
{draft_content}

## Evaluation Rubric

**1. Factual Grounding (1-5)**
Are the draft's claims supported by cited sources? Does it avoid \
unsubstantiated assertions? A score of 5 means every claim is \
well-grounded; 1 means the draft makes unsupported claims.

**2. Citation Integration (1-5)**
Are inline citations present, correctly numbered (from [1] to \
[{num_sources}]), and contextually appropriate? Are they woven naturally \
into the text rather than clustered? A score of 5 means citations are \
thorough and well-placed.

**3. Clarity & Coherence (1-5)**
Is the writing clear, logically structured, and free of jargon or filler? \
Do paragraphs flow naturally? A score of 5 means exceptional readability \
and organization.

**4. Brief Relevance (1-5)**
Does the draft directly address the topic, serve the target audience, and \
match the requested tone? A score of 5 means perfect alignment with the brief.

Return your evaluation as JSON matching the schema in your system \
instructions. The overall_score should be the average of the four \
criterion scores."""
