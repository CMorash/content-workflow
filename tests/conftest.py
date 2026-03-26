"""Shared test fixtures for the content workflow test suite."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from models import (
    CorpusPassage,
    RetrievedPassage,
    RetrievalResult,
    TopicBrief,
)


# ---------------------------------------------------------------------------
# Mock LLM response data
# ---------------------------------------------------------------------------

MOCK_DRAFT_TEXT = (
    "Topic clusters have emerged as a foundational SEO strategy for organizing "
    "content at scale [1]. By linking detailed cluster pages to a central pillar "
    "page, sites establish clear topical authority signals that search engines "
    "reward with improved visibility.\n\n"
    "The effectiveness of this approach is amplified by strategic internal "
    "linking, which helps search engines understand the relationships between "
    "content pieces and distributes page authority throughout the cluster [2]. "
    "This architecture mirrors how modern search engines process topical "
    "relevance.\n\n"
    "Supporting this structure with thorough keyword research ensures each "
    "cluster page targets the right search queries [3]. Starting from seed "
    "topics and expanding through competitive analysis creates a comprehensive "
    "content map that captures traffic across the full intent spectrum."
)

MOCK_EVAL_JSON = """{
  "scores": [
    {
      "criterion": "Factual Grounding",
      "score": 4,
      "explanation": "Claims are well-supported by the provided source passages."
    },
    {
      "criterion": "Citation Integration",
      "score": 5,
      "explanation": "Citations are present, correctly numbered, and naturally integrated."
    },
    {
      "criterion": "Clarity & Coherence",
      "score": 4,
      "explanation": "Well-structured paragraphs with clear logical flow."
    },
    {
      "criterion": "Brief Relevance",
      "score": 4,
      "explanation": "Directly addresses the topic and serves the target audience."
    }
  ],
  "overall_score": 4.25,
  "summary": "A well-grounded draft that effectively uses citations and addresses the brief."
}"""


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_brief() -> TopicBrief:
    """A representative topic brief for testing."""
    return TopicBrief(
        topic="How topic clusters improve SEO performance",
        target_audience="content marketers and SEO professionals",
        tone="professional and informative",
    )


@pytest.fixture
def sample_passages() -> list[CorpusPassage]:
    """A small set of test passages with known content."""
    return [
        CorpusPassage(
            passage_id="test-001",
            text=(
                "Topic clusters organize content around pillar pages linked to "
                "detailed cluster pages covering specific subtopics."
            ),
            title="Topic Clusters Guide",
            source="Test Source A",
            url="https://example.com/topic-clusters",
        ),
        CorpusPassage(
            passage_id="test-002",
            text=(
                "Internal linking helps search engines understand content "
                "relationships and distributes page authority."
            ),
            title="Internal Linking Best Practices",
            source="Test Source B",
            url="https://example.com/internal-linking",
        ),
        CorpusPassage(
            passage_id="test-003",
            text=(
                "Keyword research starts with seed topics and expands through "
                "competitor gap analysis and search suggestion mining."
            ),
            title="Keyword Research Guide",
            source="Test Source C",
            url="https://example.com/keyword-research",
        ),
    ]


@pytest.fixture
def sample_retrieved_passages(sample_passages) -> list[RetrievedPassage]:
    """Retrieved passages with scores and ranks for downstream testing."""
    return [
        RetrievedPassage(passage=sample_passages[0], score=0.85, rank=1),
        RetrievedPassage(passage=sample_passages[1], score=0.72, rank=2),
        RetrievedPassage(passage=sample_passages[2], score=0.61, rank=3),
    ]


@pytest.fixture
def sample_retrieval_result(sample_retrieved_passages) -> RetrievalResult:
    """A complete retrieval result for testing generation and eval stages."""
    return RetrievalResult(
        query="topic clusters SEO",
        passages=sample_retrieved_passages,
        method="tfidf",
    )


@pytest.fixture
def mock_genai_client():
    """Patch the Google GenAI Client so no real API calls are made.

    Yields the mock client instance (i.e. what genai.Client() returns),
    allowing tests to configure return values on
    ``mock_client.models.generate_content``.
    """
    with patch("google.genai.Client") as MockClientClass:
        mock_client = MockClientClass.return_value
        yield mock_client
