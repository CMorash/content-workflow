"""Tests for rubric-based draft evaluation.

Tests eval prompt construction, LLM response parsing, score validation,
and error handling for malformed responses.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from models import EvalResult, TopicBrief
from prompts import EVAL_SYSTEM_PROMPT, build_eval_prompt
from workflow import ContentWorkflow


# Inline mock data
_MOCK_DRAFT = (
    "Topic clusters improve SEO by organizing content around pillar pages [1]. "
    "Internal linking distributes authority [2]. "
    "Keyword research guides targeting [3]."
)

_MOCK_EVAL_JSON = """{
  "scores": [
    {"criterion": "Factual Grounding", "score": 4, "explanation": "Well-sourced."},
    {"criterion": "Citation Integration", "score": 5, "explanation": "Excellent."},
    {"criterion": "Clarity & Coherence", "score": 4, "explanation": "Clear."},
    {"criterion": "Brief Relevance", "score": 4, "explanation": "On target."}
  ],
  "overall_score": 4.25,
  "summary": "Strong draft with good citation usage."
}"""


class TestEvalPromptConstruction:
    """Tests for evaluation prompt building."""

    def test_includes_draft_content(self, sample_brief):
        prompt = build_eval_prompt(_MOCK_DRAFT, sample_brief, num_sources=3)
        assert _MOCK_DRAFT in prompt

    def test_includes_topic(self, sample_brief):
        prompt = build_eval_prompt(_MOCK_DRAFT, sample_brief, num_sources=3)
        assert sample_brief.topic in prompt

    def test_includes_all_rubric_criteria(self, sample_brief):
        prompt = build_eval_prompt(_MOCK_DRAFT, sample_brief, num_sources=3)
        assert "Factual Grounding" in prompt
        assert "Citation Integration" in prompt
        assert "Clarity" in prompt
        assert "Brief Relevance" in prompt

    def test_includes_source_count(self, sample_brief):
        prompt = build_eval_prompt(_MOCK_DRAFT, sample_brief, num_sources=5)
        assert "[5]" in prompt

    def test_system_prompt_specifies_json(self):
        assert "JSON" in EVAL_SYSTEM_PROMPT
        assert "scores" in EVAL_SYSTEM_PROMPT


class TestEvalResponseParsing:
    """Tests for parsing and validating LLM evaluation responses."""

    def test_parse_valid_response(self):
        result = ContentWorkflow._parse_eval_response(_MOCK_EVAL_JSON)
        assert isinstance(result, EvalResult)
        assert len(result.scores) == 4

    def test_scores_within_range(self):
        result = ContentWorkflow._parse_eval_response(_MOCK_EVAL_JSON)
        for score in result.scores:
            assert 1.0 <= score.score <= 5.0
        assert 1.0 <= result.overall_score <= 5.0

    def test_overall_score_matches(self):
        result = ContentWorkflow._parse_eval_response(_MOCK_EVAL_JSON)
        assert result.overall_score == 4.25

    def test_criteria_names_present(self):
        result = ContentWorkflow._parse_eval_response(_MOCK_EVAL_JSON)
        criteria = {s.criterion for s in result.scores}
        assert "Factual Grounding" in criteria
        assert "Citation Integration" in criteria
        assert "Clarity & Coherence" in criteria
        assert "Brief Relevance" in criteria

    def test_summary_populated(self):
        result = ContentWorkflow._parse_eval_response(_MOCK_EVAL_JSON)
        assert len(result.summary) > 0

    def test_invalid_json_raises_valueerror(self):
        with pytest.raises(ValueError):
            ContentWorkflow._parse_eval_response("This contains no JSON at all.")

    def test_missing_scores_field_raises(self):
        with pytest.raises(ValueError, match="missing required"):
            ContentWorkflow._parse_eval_response('{"summary": "No scores here."}')

    def test_parse_json_wrapped_in_code_fence(self):
        """Parser should handle JSON wrapped in markdown code blocks."""
        wrapped = f"```json\n{_MOCK_EVAL_JSON}\n```"
        result = ContentWorkflow._parse_eval_response(wrapped)
        assert isinstance(result, EvalResult)
        assert len(result.scores) == 4

    def test_parse_json_with_surrounding_prose(self):
        """Parser should extract JSON embedded in reasoning text."""
        noisy = f"Here is my evaluation:\n\n{_MOCK_EVAL_JSON}\n\nHope that helps!"
        result = ContentWorkflow._parse_eval_response(noisy)
        assert isinstance(result, EvalResult)
        assert result.overall_score == 4.25

    def test_score_clamped_above_max(self):
        data = {
            "scores": [
                {"criterion": "Test", "score": 7, "explanation": "Over max"},
            ],
            "overall_score": 7,
            "summary": "Test",
        }
        result = ContentWorkflow._parse_eval_response(json.dumps(data))
        assert result.scores[0].score == 5.0
        assert result.overall_score == 5.0

    def test_score_clamped_below_min(self):
        data = {
            "scores": [
                {"criterion": "Test", "score": -1, "explanation": "Under min"},
            ],
            "overall_score": -1,
            "summary": "Test",
        }
        result = ContentWorkflow._parse_eval_response(json.dumps(data))
        assert result.scores[0].score == 1.0
        assert result.overall_score == 1.0

    def test_fallback_overall_score_computation(self):
        """Missing overall_score should be computed as the mean of criterion scores."""
        data = {
            "scores": [
                {"criterion": "A", "score": 4, "explanation": "Good"},
                {"criterion": "B", "score": 2, "explanation": "Needs work"},
            ],
            "summary": "Mixed.",
        }
        result = ContentWorkflow._parse_eval_response(json.dumps(data))
        assert result.overall_score == 3.0

    def test_missing_explanation_defaults_empty(self):
        data = {
            "scores": [{"criterion": "Test", "score": 4}],
            "overall_score": 4,
            "summary": "Fine.",
        }
        result = ContentWorkflow._parse_eval_response(json.dumps(data))
        assert result.scores[0].explanation == ""


class TestEvalPipeline:
    """Integration tests for the evaluation step within the full pipeline."""

    def test_pipeline_produces_eval_result(self, mock_genai_client, sample_brief):
        mock_genai_client.models.generate_content.side_effect = [
            MagicMock(text=_MOCK_DRAFT),
            MagicMock(text=_MOCK_EVAL_JSON),
        ]

        wf = ContentWorkflow(api_key="test-key")
        result = wf.run(sample_brief)

        assert isinstance(result.eval_result, EvalResult)
        assert len(result.eval_result.scores) == 4
        assert 1.0 <= result.eval_result.overall_score <= 5.0
        assert len(result.eval_result.summary) > 0

    def test_pipeline_latency_tracked(self, mock_genai_client, sample_brief):
        mock_genai_client.models.generate_content.side_effect = [
            MagicMock(text=_MOCK_DRAFT),
            MagicMock(text=_MOCK_EVAL_JSON),
        ]

        wf = ContentWorkflow(api_key="test-key")
        result = wf.run(sample_brief)

        assert result.latency.retrieval_ms >= 0
        assert result.latency.generation_ms >= 0
        assert result.latency.evaluation_ms >= 0
        assert result.latency.total_ms > 0

    def test_pipeline_model_recorded(self, mock_genai_client, sample_brief):
        mock_genai_client.models.generate_content.side_effect = [
            MagicMock(text=_MOCK_DRAFT),
            MagicMock(text=_MOCK_EVAL_JSON),
        ]

        wf = ContentWorkflow(model="gemini-2.5-flash", api_key="test-key")
        result = wf.run(sample_brief)

        assert result.model == "gemini-2.5-flash"
        assert result.retrieval_method == "tfidf"
