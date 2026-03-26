"""CLI entry point for the content draft workflow.

Usage:
    python run.py "Your topic here"
    python run.py "Your topic here" --retriever embedding --top-k 3
    python run.py "Your topic here" --json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from dotenv import load_dotenv

from models import TopicBrief, PipelineResult
from workflow import ContentWorkflow

load_dotenv()


def format_result(result: PipelineResult) -> str:
    """Format a PipelineResult for human-readable terminal output.

    Args:
        result: Completed pipeline result to display.

    Returns:
        Formatted multi-line string.
    """
    lines: list[str] = []

    lines.append("")
    lines.append("=" * 70)
    lines.append("  Content Draft Workflow — Results")
    lines.append("=" * 70)

    lines.append("")
    lines.append(f"  Topic:      {result.brief.topic}")
    lines.append(f"  Audience:   {result.brief.target_audience}")
    lines.append(f"  Tone:       {result.brief.tone}")
    lines.append(f"  Model:      {result.model}")
    lines.append(f"  Retrieval:  {result.retrieval_method}")

    lines.append("")
    lines.append("-" * 70)
    lines.append("  DRAFT")
    lines.append("-" * 70)
    lines.append("")
    for paragraph in result.draft.content.strip().split("\n\n"):
        lines.append(f"  {paragraph.strip()}")
        lines.append("")

    lines.append("-" * 70)
    lines.append("  SOURCES")
    lines.append("-" * 70)
    for src in result.draft.cited_sources:
        lines.append(f"  [{src.index}] {src.title} ({src.source})")
        lines.append(f"      {src.url}")

    lines.append("")
    lines.append("-" * 70)
    lines.append("  EVALUATION")
    lines.append("-" * 70)
    for score in result.eval_result.scores:
        filled = int(round(score.score))
        bar = "\u2588" * filled + "\u2591" * (5 - filled)
        lines.append(f"  {score.criterion:<22} {bar}  {score.score}/5")
        lines.append(f"    {score.explanation}")
    lines.append("")
    filled = int(round(result.eval_result.overall_score))
    bar = "\u2588" * filled + "\u2591" * (5 - filled)
    lines.append(f"  {'Overall':<22} {bar}  {result.eval_result.overall_score}/5")
    lines.append(f"    {result.eval_result.summary}")

    lines.append("")
    lines.append("-" * 70)
    lines.append("  LATENCY")
    lines.append("-" * 70)
    lines.append(f"  Retrieval:   {result.latency.retrieval_ms:>9.1f} ms")
    lines.append(f"  Generation:  {result.latency.generation_ms:>9.1f} ms")
    lines.append(f"  Evaluation:  {result.latency.evaluation_ms:>9.1f} ms")
    lines.append(f"  Total:       {result.latency.total_ms:>9.1f} ms")
    lines.append("")

    return "\n".join(lines)


def main() -> None:
    """Parse CLI arguments and execute the content workflow."""
    parser = argparse.ArgumentParser(
        description="Content Brief-to-Draft LLM Workflow",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            '  python run.py "How topic clusters improve SEO"\n'
            '  python run.py "Content audit best practices" --retriever embedding\n'
            '  python run.py "E-E-A-T guidelines" --json --top-k 3\n'
        ),
    )
    parser.add_argument("topic", help="Topic or brief for content generation")
    parser.add_argument(
        "--audience",
        default="content marketers and SEO professionals",
        help="Target audience (default: content marketers and SEO professionals)",
    )
    parser.add_argument(
        "--tone",
        default="professional and informative",
        help="Desired writing tone (default: professional and informative)",
    )
    parser.add_argument(
        "--retriever",
        choices=["tfidf", "embedding"],
        default="tfidf",
        help="Retrieval strategy (default: tfidf)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of source passages to retrieve (default: 5)",
    )
    parser.add_argument(
        "--model",
        default="gemini-2.5-flash",
        help="Gemini model for generation and eval (default: gemini-2.5-flash)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Output raw JSON instead of formatted text",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    brief = TopicBrief(
        topic=args.topic,
        target_audience=args.audience,
        tone=args.tone,
    )

    try:
        workflow = ContentWorkflow(
            model=args.model,
            retriever_type=args.retriever,
            top_k=args.top_k,
        )
        result = workflow.run(brief)
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        logging.getLogger(__name__).exception("Pipeline failed")
        print(f"Pipeline failed: {exc}", file=sys.stderr)
        sys.exit(1)

    if args.json_output:
        print(json.dumps(result.model_dump(), indent=2))
    else:
        print(format_result(result))


if __name__ == "__main__":
    main()
