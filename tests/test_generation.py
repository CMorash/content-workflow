"""Tests for draft generation logic.

Tests prompt construction and LLM-based draft generation with mocked
API calls. Verifies prompts contain required elements and that draft
outputs are correctly structured.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from models import DraftOutput, TopicBrief
from prompts import GENERATION_SYSTEM_PROMPT, build_generation_prompt
from workflow import ContentWorkflow


# Inline mock responses (avoids cross-module conftest imports)
_MOCK_DRAFT = (
    "Topic clusters have emerged as a foundational SEO strategy [1]. "
    "Internal linking amplifies their effectiveness [2]. "
    "Keyword research completes the picture [3]."
)

_MOCK_EVAL_JSON = """{
  "scores": [
    {"criterion": "Factual Grounding", "score": 4, "explanation": "Good."},
    {"criterion": "Citation Integration", "score": 4, "explanation": "Good."},
    {"criterion": "Clarity & Coherence", "score": 4, "explanation": "Good."},
    {"criterion": "Brief Relevance", "score": 4, "explanation": "Good."}
  ],
  "overall_score": 4.0,
  "summary": "Solid draft."
}"""


class TestPromptConstruction:
    """Tests for generation prompt building."""

    def test_prompt_includes_topic(self, sample_brief, sample_retrieved_passages):
        prompt = build_generation_prompt(sample_brief, sample_retrieved_passages)
        assert sample_brief.topic in prompt

    def test_prompt_includes_audience(self, sample_brief, sample_retrieved_passages):
        prompt = build_generation_prompt(sample_brief, sample_retrieved_passages)
        assert sample_brief.target_audience in prompt

    def test_prompt_includes_tone(self, sample_brief, sample_retrieved_passages):
        prompt = build_generation_prompt(sample_brief, sample_retrieved_passages)
        assert sample_brief.tone in prompt

    def test_prompt_includes_all_source_texts(
        self, sample_brief, sample_retrieved_passages
    ):
        prompt = build_generation_prompt(sample_brief, sample_retrieved_passages)
        for p in sample_retrieved_passages:
            assert p.passage.text in prompt

    def test_prompt_includes_citation_numbers(
        self, sample_brief, sample_retrieved_passages
    ):
        prompt = build_generation_prompt(sample_brief, sample_retrieved_passages)
        for p in sample_retrieved_passages:
            assert f"[{p.rank}]" in prompt

    def test_prompt_includes_source_titles(
        self, sample_brief, sample_retrieved_passages
    ):
        prompt = build_generation_prompt(sample_brief, sample_retrieved_passages)
        for p in sample_retrieved_passages:
            assert p.passage.title in prompt

    def test_prompt_includes_citation_instructions(
        self, sample_brief, sample_retrieved_passages
    ):
        prompt = build_generation_prompt(sample_brief, sample_retrieved_passages)
        lower = prompt.lower()
        assert "cite" in lower or "citation" in lower

    def test_system_prompt_mandates_citations(self):
        assert "[1]" in GENERATION_SYSTEM_PROMPT
        assert "citation" in GENERATION_SYSTEM_PROMPT.lower()

    def test_prompt_with_additional_context(self, sample_retrieved_passages):
        brief = TopicBrief(
            topic="Test topic",
            additional_context="Focus on B2B applications.",
        )
        prompt = build_generation_prompt(brief, sample_retrieved_passages)
        assert "Focus on B2B applications" in prompt


class TestDraftGeneration:
    """Integration tests for draft generation with mocked LLM."""

    def test_pipeline_produces_draft(self, mock_genai_client, sample_brief):
        mock_genai_client.models.generate_content.side_effect = [
            MagicMock(text=_MOCK_DRAFT),
            MagicMock(text=_MOCK_EVAL_JSON),
        ]

        wf = ContentWorkflow(api_key="test-key")
        result = wf.run(sample_brief)

        assert isinstance(result.draft, DraftOutput)
        assert len(result.draft.content) > 0

    def test_draft_includes_cited_sources(self, mock_genai_client, sample_brief):
        mock_genai_client.models.generate_content.side_effect = [
            MagicMock(text=_MOCK_DRAFT),
            MagicMock(text=_MOCK_EVAL_JSON),
        ]

        wf = ContentWorkflow(api_key="test-key")
        result = wf.run(sample_brief)

        assert len(result.draft.cited_sources) > 0
        for src in result.draft.cited_sources:
            assert src.index > 0
            assert len(src.title) > 0
            assert len(src.url) > 0

    def test_llm_called_with_correct_model(self, mock_genai_client, sample_brief):
        mock_genai_client.models.generate_content.side_effect = [
            MagicMock(text=_MOCK_DRAFT),
            MagicMock(text=_MOCK_EVAL_JSON),
        ]

        wf = ContentWorkflow(model="gemini-2.5-flash", api_key="test-key")
        wf.run(sample_brief)

        first_call = mock_genai_client.models.generate_content.call_args_list[0]
        assert first_call.kwargs["model"] == "gemini-2.5-flash"

    def test_retry_on_transient_failure(self, mock_genai_client, sample_brief):
        """Pipeline should recover from transient API errors via retry."""
        mock_genai_client.models.generate_content.side_effect = [
            Exception("API rate limit"),
            Exception("API rate limit"),
            MagicMock(text=_MOCK_DRAFT),
            MagicMock(text=_MOCK_EVAL_JSON),
        ]

        with patch("workflow.time.sleep"):
            wf = ContentWorkflow(api_key="test-key")
            result = wf.run(sample_brief)

        assert len(result.draft.content) > 0
        assert mock_genai_client.models.generate_content.call_count >= 3
