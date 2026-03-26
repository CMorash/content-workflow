"""Core content workflow pipeline: retrieval → generation → evaluation.

Orchestrates the end-to-end content generation process with structured
outputs, retry logic with exponential backoff, and per-step latency
instrumentation.
"""

from __future__ import annotations

import json
import logging
import os
import random
import re
import time
from functools import wraps
from typing import Callable, TypeVar

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from corpus import EmbeddingRetriever, Retriever, TFIDFRetriever
from models import (
    CitedSource,
    DraftOutput,
    EvalResult,
    EvalScore,
    PipelineResult,
    RetrievalResult,
    StepLatency,
    TopicBrief,
)
from prompts import (
    EVAL_SYSTEM_PROMPT,
    GENERATION_SYSTEM_PROMPT,
    build_eval_prompt,
    build_generation_prompt,
)

logger = logging.getLogger(__name__)

T = TypeVar("T")


_NON_RETRYABLE_STATUS_CODES = {400, 401, 403, 404}


def _is_retryable(exc: Exception) -> bool:
    """Determine whether an API exception is transient and worth retrying.

    Retries on rate limits (429) and server errors (5xx). Fails fast on
    client errors like bad model names (404), auth failures (401/403),
    and malformed requests (400).
    """
    if isinstance(exc, genai_errors.APIError):
        return exc.code not in _NON_RETRYABLE_STATUS_CODES
    return True


def retry_with_backoff(
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
) -> Callable:
    """Decorator that retries a function with exponential backoff and jitter.

    Implements a standard retry pattern suitable for transient API failures
    (rate limits, timeouts, 5xx errors). Jitter prevents thundering-herd
    effects when multiple requests retry simultaneously.

    Non-retryable errors (404, 401, 403, 400) are raised immediately
    without consuming retry attempts.

    Args:
        max_retries: Maximum retry attempts after initial failure.
        base_delay: Base delay in seconds before first retry.
        max_delay: Maximum delay cap in seconds.

    Returns:
        Decorated function with retry behavior.
    """

    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        def wrapper(*args, **kwargs) -> T:
            last_exception: Exception | None = None
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except Exception as exc:
                    if not _is_retryable(exc):
                        logger.error(
                            "Non-retryable error in %s: %s", func.__name__, exc
                        )
                        raise
                    last_exception = exc
                    if attempt < max_retries:
                        delay = min(
                            base_delay * (2**attempt) + random.uniform(0, 1),
                            max_delay,
                        )
                        logger.warning(
                            "Attempt %d/%d failed for %s: %s. Retrying in %.1fs...",
                            attempt + 1,
                            max_retries + 1,
                            func.__name__,
                            exc,
                            delay,
                        )
                        time.sleep(delay)
                    else:
                        logger.error(
                            "All %d attempts exhausted for %s: %s",
                            max_retries + 1,
                            func.__name__,
                            exc,
                        )
            raise last_exception  # type: ignore[misc]

        return wrapper

    return decorator


class ContentWorkflow:
    """End-to-end content generation pipeline.

    Orchestrates a three-stage pipeline:
        1. **Retrieval** — find relevant source passages from the corpus
        2. **Generation** — produce a cited draft via LLM
        3. **Evaluation** — score the draft against a quality rubric via LLM

    Each stage is independently timed. LLM calls include retry logic with
    exponential backoff for resilience against transient API failures.

    Args:
        model: Gemini model name for generation and evaluation.
        retriever_type: Retrieval strategy — "tfidf" (default) or "embedding".
        retriever: Pre-built retriever instance (overrides retriever_type).
        top_k: Number of source passages to retrieve.
        api_key: Google API key. Falls back to GOOGLE_API_KEY env var.
    """

    def __init__(
        self,
        model: str = "gemini-2.5-flash",
        retriever_type: str = "tfidf",
        retriever: Retriever | None = None,
        top_k: int = 5,
        api_key: str | None = None,
    ) -> None:
        self._model = model
        self._top_k = top_k

        resolved_key = api_key or os.environ.get("GOOGLE_API_KEY")
        if not resolved_key:
            raise ValueError(
                "Google API key required. Set GOOGLE_API_KEY environment "
                "variable or pass api_key directly."
            )

        self._client = genai.Client(api_key=resolved_key)
        self._retriever = retriever or self._build_retriever(
            retriever_type, resolved_key
        )

    @staticmethod
    def _build_retriever(retriever_type: str, api_key: str) -> Retriever:
        """Instantiate the configured retrieval strategy.

        Args:
            retriever_type: One of "tfidf" or "embedding".
            api_key: Google API key (used only for embedding retriever).

        Returns:
            A Retriever implementation.

        Raises:
            ValueError: If retriever_type is not recognized.
        """
        if retriever_type == "tfidf":
            return TFIDFRetriever()
        elif retriever_type == "embedding":
            return EmbeddingRetriever(api_key=api_key)
        else:
            raise ValueError(
                f"Unknown retriever type '{retriever_type}'. "
                "Choose 'tfidf' or 'embedding'."
            )

    def run(self, brief: TopicBrief) -> PipelineResult:
        """Execute the full content pipeline.

        Args:
            brief: Topic specification for content generation.

        Returns:
            PipelineResult with the draft, evaluation, sources, and latency.

        Raises:
            ValueError: If LLM responses cannot be parsed.
            Exception: If all retry attempts are exhausted on LLM calls.
        """
        pipeline_start = time.perf_counter()

        # Stage 1: Retrieval
        retrieval_start = time.perf_counter()
        retrieval_result = self._retriever.retrieve(brief.topic, top_k=self._top_k)
        retrieval_ms = (time.perf_counter() - retrieval_start) * 1000
        logger.info(
            "Retrieval completed in %.1fms (%s, %d passages)",
            retrieval_ms,
            retrieval_result.method,
            len(retrieval_result.passages),
        )

        # Stage 2: Generation
        generation_start = time.perf_counter()
        draft = self._generate_draft(brief, retrieval_result)
        generation_ms = (time.perf_counter() - generation_start) * 1000
        logger.info("Generation completed in %.1fms", generation_ms)

        # Stage 3: Evaluation
        eval_start = time.perf_counter()
        eval_result = self._evaluate_draft(
            draft, brief, len(retrieval_result.passages)
        )
        eval_ms = (time.perf_counter() - eval_start) * 1000
        logger.info("Evaluation completed in %.1fms", eval_ms)

        total_ms = (time.perf_counter() - pipeline_start) * 1000

        return PipelineResult(
            brief=brief,
            draft=draft,
            eval_result=eval_result,
            latency=StepLatency(
                retrieval_ms=round(retrieval_ms, 2),
                generation_ms=round(generation_ms, 2),
                evaluation_ms=round(eval_ms, 2),
                total_ms=round(total_ms, 2),
            ),
            retrieval_method=retrieval_result.method,
            model=self._model,
        )

    @retry_with_backoff(max_retries=3, base_delay=1.0)
    def _generate_draft(
        self,
        brief: TopicBrief,
        retrieval_result: RetrievalResult,
    ) -> DraftOutput:
        """Generate a cited content draft via LLM.

        Args:
            brief: The topic brief.
            retrieval_result: Retrieved source passages.

        Returns:
            DraftOutput with content and cited source metadata.

        Raises:
            ValueError: If the LLM returns an empty response.
        """
        user_prompt = build_generation_prompt(brief, retrieval_result.passages)

        response = self._client.models.generate_content(
            model=self._model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=GENERATION_SYSTEM_PROMPT,
                temperature=0.7,
                max_output_tokens=1500,
            ),
        )

        draft_text = response.text
        if not draft_text:
            raise ValueError("LLM returned empty response for draft generation.")

        cited_sources = [
            CitedSource(
                index=p.rank,
                passage_id=p.passage.passage_id,
                title=p.passage.title,
                source=p.passage.source,
                url=p.passage.url,
            )
            for p in retrieval_result.passages
        ]

        return DraftOutput(content=draft_text, cited_sources=cited_sources)

    @retry_with_backoff(max_retries=3, base_delay=1.0)
    def _evaluate_draft(
        self,
        draft: DraftOutput,
        brief: TopicBrief,
        num_sources: int,
    ) -> EvalResult:
        """Evaluate the draft against a quality rubric via LLM.

        Args:
            draft: The generated draft to evaluate.
            brief: The original topic brief for relevance scoring.
            num_sources: Number of source passages provided during generation.

        Returns:
            EvalResult with per-criterion scores and overall assessment.

        Raises:
            ValueError: If the LLM response cannot be parsed as valid eval JSON.
        """
        user_prompt = build_eval_prompt(draft.content, brief, num_sources)

        response = self._client.models.generate_content(
            model=self._model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=EVAL_SYSTEM_PROMPT,
                temperature=0.0,
                max_output_tokens=1000,
                response_mime_type="application/json",
                thinking_config=types.ThinkingConfig(thinking_budget=0),
            ),
        )

        raw_json = response.text
        if not raw_json:
            raise ValueError("LLM returned empty response for evaluation.")

        return self._parse_eval_response(raw_json)

    @staticmethod
    def _extract_json(text: str) -> str:
        """Extract a JSON object from potentially noisy LLM output.

        Handles three common cases:
        1. Clean JSON (returned as-is)
        2. JSON wrapped in markdown code fences (```json ... ```)
        3. JSON embedded in surrounding prose (extracted by brace matching)

        Args:
            text: Raw LLM output that should contain JSON.

        Returns:
            Extracted JSON string.

        Raises:
            ValueError: If no JSON object can be located in the text.
        """
        stripped = text.strip()

        # Case 1: already valid JSON
        if stripped.startswith("{"):
            return stripped

        # Case 2: markdown code fences
        fence_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", stripped, re.DOTALL)
        if fence_match:
            return fence_match.group(1).strip()

        # Case 3: find the outermost { ... } in the text
        start = stripped.find("{")
        if start != -1:
            depth = 0
            for i in range(start, len(stripped)):
                if stripped[i] == "{":
                    depth += 1
                elif stripped[i] == "}":
                    depth -= 1
                    if depth == 0:
                        return stripped[start : i + 1]

        raise ValueError(
            f"Could not locate a JSON object in the LLM response: "
            f"{stripped[:200]}..."
        )

    @staticmethod
    def _parse_eval_response(raw_text: str) -> EvalResult:
        """Parse and validate the LLM's evaluation response.

        Handles JSON extraction from noisy output, score clamping (1-5
        range), fallback overall score computation, and graceful handling
        of minor schema deviations.

        Args:
            raw_text: Raw text from the eval LLM call (may contain JSON
                wrapped in markdown fences or surrounded by prose).

        Returns:
            Validated EvalResult model.

        Raises:
            ValueError: If the response cannot be parsed or is missing
                required fields.
        """
        json_str = ContentWorkflow._extract_json(raw_text)

        try:
            data = json.loads(json_str)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Eval response is not valid JSON: {exc}") from exc

        if "scores" not in data:
            raise ValueError("Eval response missing required 'scores' field.")

        scores = [
            EvalScore(
                criterion=s["criterion"],
                score=max(1.0, min(5.0, float(s["score"]))),
                explanation=s.get("explanation", ""),
            )
            for s in data["scores"]
        ]

        overall = float(data.get("overall_score", 0))
        if overall == 0 and scores:
            overall = sum(s.score for s in scores) / len(scores)
        overall = max(1.0, min(5.0, overall))

        return EvalResult(
            scores=scores,
            overall_score=round(overall, 2),
            summary=data.get("summary", ""),
        )
