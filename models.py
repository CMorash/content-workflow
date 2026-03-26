"""Pydantic models for the content workflow pipeline.

Defines structured inputs and outputs for each pipeline stage:
retrieval, draft generation, evaluation, and the overall result.
"""

from pydantic import BaseModel, Field


class CorpusPassage(BaseModel):
    """A single passage from the in-memory content corpus.

    Attributes:
        passage_id: Unique identifier for the passage.
        text: The passage content.
        title: Title of the source document.
        source: Organization or author of the source.
        url: URL of the original source.
    """

    passage_id: str
    text: str
    title: str
    source: str
    url: str


class TopicBrief(BaseModel):
    """Input specification for content generation.

    Attributes:
        topic: The main topic or subject to write about.
        target_audience: Intended audience for the content.
        tone: Desired tone of the generated content.
        additional_context: Any extra context to guide generation.
    """

    topic: str
    target_audience: str = "content marketers and SEO professionals"
    tone: str = "professional and informative"
    additional_context: str = ""


class RetrievedPassage(BaseModel):
    """A corpus passage returned by retrieval with its relevance score.

    Attributes:
        passage: The retrieved corpus passage.
        score: Similarity score (higher is more relevant).
        rank: Position in the ranked retrieval results (1-indexed).
    """

    passage: CorpusPassage
    score: float
    rank: int


class RetrievalResult(BaseModel):
    """Output from the retrieval stage.

    Attributes:
        query: The original query used for retrieval.
        passages: Ranked list of retrieved passages.
        method: Retrieval method used ("tfidf" or "embedding").
    """

    query: str
    passages: list[RetrievedPassage]
    method: str


class CitedSource(BaseModel):
    """A source cited in the generated draft.

    Attributes:
        index: Citation number as it appears in the draft (e.g., 1 for [1]).
        passage_id: ID of the source passage from the corpus.
        title: Title of the source.
        source: Organization or author.
        url: URL of the original source.
    """

    index: int
    passage_id: str
    title: str
    source: str
    url: str


class DraftOutput(BaseModel):
    """Output from the draft generation stage.

    Attributes:
        content: The generated draft text with inline citations.
        cited_sources: List of sources referenced in the draft.
    """

    content: str
    cited_sources: list[CitedSource]


class EvalScore(BaseModel):
    """Score for a single evaluation criterion.

    Attributes:
        criterion: Name of the evaluation criterion.
        score: Numeric score from 1 (poor) to 5 (excellent).
        explanation: Brief justification for the score.
    """

    criterion: str
    score: float = Field(ge=1.0, le=5.0)
    explanation: str


class EvalResult(BaseModel):
    """Output from the rubric-based evaluation stage.

    Attributes:
        scores: Individual scores for each rubric criterion.
        overall_score: Weighted average across all criteria.
        summary: Brief overall assessment of the draft.
    """

    scores: list[EvalScore]
    overall_score: float = Field(ge=1.0, le=5.0)
    summary: str


class StepLatency(BaseModel):
    """Latency measurements for each pipeline stage in milliseconds.

    Attributes:
        retrieval_ms: Time spent on passage retrieval.
        generation_ms: Time spent on LLM draft generation.
        evaluation_ms: Time spent on LLM rubric evaluation.
        total_ms: End-to-end pipeline time.
    """

    retrieval_ms: float
    generation_ms: float
    evaluation_ms: float
    total_ms: float


class PipelineResult(BaseModel):
    """Complete output from the content workflow pipeline.

    Attributes:
        brief: The input topic brief.
        draft: Generated draft with citations.
        eval_result: Rubric-based evaluation scores.
        latency: Per-step latency measurements.
        retrieval_method: Which retrieval strategy was used.
        model: LLM model used for generation and evaluation.
    """

    brief: TopicBrief
    draft: DraftOutput
    eval_result: EvalResult
    latency: StepLatency
    retrieval_method: str
    model: str
