"""Tests for corpus retrieval logic.

Validates TF-IDF retrieval with known inputs: correct top-k selection,
ranking order, score behavior, and relevance for domain-specific queries.
No API mocking needed — TF-IDF operates entirely offline.
"""

import pytest

from corpus import CORPUS, TFIDFRetriever
from models import CorpusPassage


class TestTFIDFRetriever:
    """Tests for the TF-IDF cosine similarity retriever."""

    def test_returns_correct_top_k(self):
        retriever = TFIDFRetriever()
        result = retriever.retrieve("content marketing SEO", top_k=3)
        assert len(result.passages) == 3

    def test_method_is_tfidf(self):
        retriever = TFIDFRetriever()
        result = retriever.retrieve("topic clusters", top_k=3)
        assert result.method == "tfidf"

    def test_query_is_preserved(self):
        retriever = TFIDFRetriever()
        query = "link building strategies"
        result = retriever.retrieve(query, top_k=3)
        assert result.query == query

    def test_results_ranked_by_descending_score(self):
        retriever = TFIDFRetriever()
        result = retriever.retrieve("content marketing strategy", top_k=5)
        scores = [p.score for p in result.passages]
        assert scores == sorted(scores, reverse=True)

    def test_ranks_are_sequential(self):
        retriever = TFIDFRetriever()
        result = retriever.retrieve("SEO optimization", top_k=5)
        ranks = [p.rank for p in result.passages]
        assert ranks == list(range(1, 6))

    def test_topic_cluster_query_relevance(self):
        """A query about topic clusters should surface the topic cluster passage."""
        retriever = TFIDFRetriever()
        result = retriever.retrieve("topic cluster pillar page SEO", top_k=3)
        top_ids = [p.passage.passage_id for p in result.passages]
        assert "topic-clusters-002" in top_ids

    def test_link_building_query_relevance(self):
        """A query about backlinks should surface the link building passage."""
        retriever = TFIDFRetriever()
        result = retriever.retrieve("backlinks link building ranking", top_k=3)
        top_ids = [p.passage.passage_id for p in result.passages]
        assert "link-building-007" in top_ids

    def test_content_audit_query_relevance(self):
        """A query about auditing content should surface the audit passage."""
        retriever = TFIDFRetriever()
        result = retriever.retrieve("content audit performance metrics", top_k=3)
        top_ids = [p.passage.passage_id for p in result.passages]
        assert "content-audit-008" in top_ids

    def test_top_k_capped_at_corpus_size(self):
        retriever = TFIDFRetriever()
        result = retriever.retrieve("content", top_k=100)
        assert len(result.passages) == len(CORPUS)

    def test_scores_are_non_negative(self):
        retriever = TFIDFRetriever()
        result = retriever.retrieve("keyword research long-tail", top_k=5)
        for p in result.passages:
            assert p.score >= 0.0

    def test_custom_corpus(self):
        """Retriever should accept and correctly index a custom corpus."""
        custom = [
            CorpusPassage(
                passage_id="custom-1",
                text="Python is a programming language used in data science.",
                title="Python Overview",
                source="Test",
                url="https://example.com/python",
            ),
            CorpusPassage(
                passage_id="custom-2",
                text="JavaScript powers interactive web applications.",
                title="JavaScript Overview",
                source="Test",
                url="https://example.com/javascript",
            ),
        ]
        retriever = TFIDFRetriever(corpus=custom)
        result = retriever.retrieve("data science Python", top_k=2)
        assert result.passages[0].passage.passage_id == "custom-1"

    def test_single_result(self):
        retriever = TFIDFRetriever()
        result = retriever.retrieve("structured data schema markup", top_k=1)
        assert len(result.passages) == 1
        assert result.passages[0].rank == 1
