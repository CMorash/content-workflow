"""In-memory content corpus and retrieval implementations.

Provides a curated corpus of content marketing and SEO passages sourced from
authoritative publications, along with two retrieval strategies:

- **TF-IDF** with cosine similarity (default, offline, zero API dependency)
- **Google Embedding API** (optional, semantic search via gemini-embedding-001)

The corpus contains real, factual content from well-known industry sources
with proper attribution — enabling the generated drafts to produce meaningful
inline citations referencing actual publications.
"""

from __future__ import annotations

import logging
import os
from typing import Protocol, runtime_checkable

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from models import CorpusPassage, RetrievedPassage, RetrievalResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Corpus: curated passages from authoritative content marketing / SEO sources
# ---------------------------------------------------------------------------

CORPUS: list[CorpusPassage] = [
    CorpusPassage(
        passage_id="eeat-001",
        text=(
            "Google's E-E-A-T framework evaluates content quality through four "
            "dimensions: Experience, Expertise, Authoritativeness, and "
            "Trustworthiness. Content demonstrating first-hand experience and "
            "deep subject expertise consistently ranks higher in search results. "
            "The 2022 update added 'Experience' to the original E-A-T framework, "
            "reflecting Google's increased emphasis on content created by people "
            "with practical, real-world knowledge of the topic."
        ),
        title="Creating Helpful, Reliable, People-First Content",
        source="Google Search Central",
        url="https://developers.google.com/search/docs/fundamentals/creating-helpful-content",
    ),
    CorpusPassage(
        passage_id="topic-clusters-002",
        text=(
            "The topic cluster model organizes content around a central pillar "
            "page that provides a comprehensive overview of a broad topic, linked "
            "to detailed cluster pages covering specific subtopics. Research shows "
            "that websites adopting this architecture see measurable improvements "
            "in search visibility due to clearer topical authority signals. "
            "Internal linking between pillar and cluster pages helps search "
            "engines understand content relationships and distributes page "
            "authority throughout the cluster."
        ),
        title="Topic Clusters: The Next Evolution of Content Strategy",
        source="HubSpot",
        url="https://blog.hubspot.com/marketing/topic-clusters-seo",
    ),
    CorpusPassage(
        passage_id="search-intent-003",
        text=(
            "Search intent falls into four primary categories: informational "
            "(seeking knowledge), navigational (looking for a specific site), "
            "commercial (researching before purchase), and transactional (ready "
            "to buy or act). Aligning content format and depth to the dominant "
            "intent behind a query is one of the strongest ranking factors. Pages "
            "that mismatch intent — such as a product page ranking for an "
            "informational query — typically see high bounce rates and poor "
            "engagement signals."
        ),
        title="Understanding Search Intent for SEO",
        source="Google Search Central",
        url="https://developers.google.com/search/docs/fundamentals/do-i-need-seo",
    ),
    CorpusPassage(
        passage_id="content-briefs-004",
        text=(
            "Structured content briefs reduce revision cycles and improve "
            "first-draft quality by providing writers with clear objectives, "
            "target keywords, audience context, and competitive benchmarks before "
            "writing begins. A well-crafted brief typically includes the target "
            "search intent, recommended headings, key points to cover, tone "
            "guidelines, and links to reference material. Teams that standardize "
            "their briefing process report up to 30% fewer revision rounds."
        ),
        title="How to Write a Content Brief That Gets Results",
        source="Content Marketing Institute",
        url="https://contentmarketinginstitute.com/articles/content-brief-template/",
    ),
    CorpusPassage(
        passage_id="core-web-vitals-005",
        text=(
            "Core Web Vitals measure real-world user experience through three "
            "metrics: Largest Contentful Paint (LCP) for loading performance, "
            "Interaction to Next Paint (INP) for interactivity, and Cumulative "
            "Layout Shift (CLS) for visual stability. Google uses these metrics "
            "as ranking signals within its page experience system. Sites meeting "
            "the 'good' thresholds across all three metrics gain a modest but "
            "measurable ranking advantage, particularly in competitive SERPs "
            "where content quality is otherwise equal."
        ),
        title="Core Web Vitals and Page Experience",
        source="Google Search Central",
        url="https://developers.google.com/search/docs/appearance/core-web-vitals",
    ),
    CorpusPassage(
        passage_id="keyword-research-006",
        text=(
            "Effective keyword research starts with seed topics derived from "
            "business objectives, then expands through competitor gap analysis, "
            "search suggestion mining, and question-based query discovery. "
            "Prioritization should balance search volume against keyword "
            "difficulty, business relevance, and content gap opportunity. "
            "Long-tail keywords, while lower in individual volume, often convert "
            "at higher rates due to their specificity and clearer intent signals."
        ),
        title="Keyword Research: The Beginner's Guide",
        source="Ahrefs",
        url="https://ahrefs.com/blog/keyword-research/",
    ),
    CorpusPassage(
        passage_id="link-building-007",
        text=(
            "Backlinks remain one of the strongest ranking signals in Google's "
            "algorithm, serving as third-party endorsements of content quality "
            "and relevance. Ethical link building focuses on earning links through "
            "original research, comprehensive resources, and data-driven content "
            "that naturally attracts citations. Research consistently shows a "
            "strong correlation between the number of unique referring domains "
            "and higher search rankings, though link quality matters more than "
            "raw quantity."
        ),
        title="The Beginner's Guide to Link Building",
        source="Moz",
        url="https://moz.com/beginners-guide-to-link-building",
    ),
    CorpusPassage(
        passage_id="content-audit-008",
        text=(
            "A content audit systematically evaluates existing pages against "
            "performance metrics like organic traffic, engagement, conversions, "
            "and content freshness. Pages are categorized into four actions: keep "
            "(performing well), update (good topic but stale), consolidate (merge "
            "thin or overlapping pages), or remove (low value, cannibalizing). "
            "Regular audits prevent content decay, where once-ranking pages "
            "gradually lose visibility as competitors publish fresher, more "
            "comprehensive alternatives."
        ),
        title="How to Do a Content Audit",
        source="Semrush",
        url="https://www.semrush.com/blog/content-audit/",
    ),
    CorpusPassage(
        passage_id="featured-snippets-009",
        text=(
            "Featured snippets appear at position zero in Google's search "
            "results, displaying a direct answer extracted from a webpage. "
            "Content optimized for snippets uses clear question-and-answer "
            "formatting, concise definitions, structured lists, and tables where "
            "appropriate. Pages already ranking in the top 10 for a query are "
            "the primary candidates for snippet selection, making on-page "
            "formatting changes a high-leverage optimization for existing content."
        ),
        title="How to Optimize for Featured Snippets",
        source="Search Engine Journal",
        url="https://www.searchenginejournal.com/featured-snippets-optimization/",
    ),
    CorpusPassage(
        passage_id="b2b-content-010",
        text=(
            "B2B content marketing typically involves longer buying cycles, "
            "multiple stakeholders, and higher emphasis on demonstrating "
            "expertise and ROI. Research shows that the most effective B2B "
            "content teams map content to specific funnel stages: awareness "
            "(educational blog posts, industry reports), consideration (case "
            "studies, comparison guides), and decision (demos, pricing pages, "
            "technical documentation)."
        ),
        title="B2B Content Marketing Research",
        source="Content Marketing Institute",
        url="https://contentmarketinginstitute.com/research/",
    ),
    CorpusPassage(
        passage_id="semantic-seo-011",
        text=(
            "Semantic SEO focuses on building comprehensive topical coverage "
            "rather than targeting individual keywords in isolation. Search "
            "engines use natural language understanding to identify entities, "
            "relationships, and concepts within content, rewarding pages that "
            "thoroughly address a topic's full context. This approach involves "
            "clustering related subtopics, answering common questions within "
            "the content, and using structured data to make entity relationships "
            "explicit to crawlers."
        ),
        title="What Is Semantic SEO and Why It Matters",
        source="Search Engine Land",
        url="https://searchengineland.com/semantic-seo-guide/",
    ),
    CorpusPassage(
        passage_id="content-refresh-012",
        text=(
            "Updating and republishing existing content is one of the "
            "highest-ROI activities in content marketing. Research indicates "
            "that refreshing old blog posts with new data, improved formatting, "
            "and updated keywords can increase organic traffic to those posts by "
            "over 100%. Effective refreshes go beyond cosmetic edits: they "
            "reassess search intent, fill content gaps identified by competitive "
            "analysis, and update statistics and examples to reflect current "
            "information."
        ),
        title="The Impact of Updating Old Blog Content",
        source="HubSpot",
        url="https://blog.hubspot.com/marketing/historical-blog-seo-optimization",
    ),
    CorpusPassage(
        passage_id="internal-linking-013",
        text=(
            "Internal linking architecture directly impacts how search engines "
            "crawl, index, and distribute authority across a website. Strategic "
            "internal links guide users to related content while signaling to "
            "crawlers which pages are most important. Best practices include "
            "using descriptive anchor text, linking from high-authority pages to "
            "priority targets, maintaining a shallow click depth (ideally three "
            "clicks or fewer from the homepage), and regularly auditing for "
            "broken or orphaned links."
        ),
        title="Internal Linking for SEO: Best Practices",
        source="Moz",
        url="https://moz.com/learn/seo/internal-link",
    ),
    CorpusPassage(
        passage_id="structured-data-014",
        text=(
            "Structured data markup using Schema.org vocabulary helps search "
            "engines understand page content and enables rich results like FAQ "
            "dropdowns, how-to steps, review stars, and product information. "
            "While structured data is not a direct ranking factor, pages with "
            "rich results typically see higher click-through rates due to "
            "increased SERP visibility. Google recommends JSON-LD as the "
            "preferred format for implementing structured data."
        ),
        title="Introduction to Structured Data",
        source="Google Search Central",
        url="https://developers.google.com/search/docs/appearance/structured-data/intro-structured-data",
    ),
    CorpusPassage(
        passage_id="ai-content-015",
        text=(
            "AI-assisted content workflows are transforming content marketing "
            "operations by automating research, outline generation, and "
            "first-draft creation while preserving human editorial oversight for "
            "quality and brand voice. Effective implementations treat AI as an "
            "accelerator within existing workflows rather than a replacement for "
            "human judgment. Key concerns include ensuring factual accuracy "
            "through source grounding, maintaining originality, and meeting "
            "Google's helpful content standards regardless of how content is "
            "produced."
        ),
        title="AI in Content Marketing: Current State and Best Practices",
        source="Marketing AI Institute",
        url="https://www.marketingaiinstitute.com/blog/ai-in-content-marketing",
    ),
]


# ---------------------------------------------------------------------------
# Retriever protocol + implementations
# ---------------------------------------------------------------------------


@runtime_checkable
class Retriever(Protocol):
    """Protocol for corpus retrieval strategies."""

    def retrieve(self, query: str, top_k: int = 5) -> RetrievalResult:
        """Retrieve the most relevant passages for a given query.

        Args:
            query: The search query or topic brief.
            top_k: Number of top passages to return.

        Returns:
            RetrievalResult with ranked passages and scores.
        """
        ...


class TFIDFRetriever:
    """TF-IDF based retriever with cosine similarity ranking.

    Uses scikit-learn's TfidfVectorizer to build term-frequency inverse
    document-frequency representations of the corpus, then ranks passages
    by cosine similarity to the query vector. Operates entirely offline
    with no API dependencies.

    The bigram range (1,2) captures meaningful multi-word phrases like
    "topic cluster" or "link building" that unigrams alone would miss.

    Args:
        corpus: List of passages to index. Defaults to the built-in corpus.
    """

    def __init__(self, corpus: list[CorpusPassage] | None = None) -> None:
        self._corpus = corpus or CORPUS
        self._vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=10_000,
        )
        self._corpus_texts = [p.text for p in self._corpus]
        self._tfidf_matrix = self._vectorizer.fit_transform(self._corpus_texts)

    def retrieve(self, query: str, top_k: int = 5) -> RetrievalResult:
        """Retrieve top-k passages by TF-IDF cosine similarity.

        Args:
            query: The search query.
            top_k: Number of passages to return.

        Returns:
            RetrievalResult with passages ranked by descending similarity.
        """
        query_vec = self._vectorizer.transform([query])
        similarities = cosine_similarity(query_vec, self._tfidf_matrix).flatten()

        top_k = min(top_k, len(self._corpus))
        top_indices = np.argsort(similarities)[::-1][:top_k]

        passages = [
            RetrievedPassage(
                passage=self._corpus[idx],
                score=float(similarities[idx]),
                rank=rank + 1,
            )
            for rank, idx in enumerate(top_indices)
        ]

        return RetrievalResult(query=query, passages=passages, method="tfidf")


class EmbeddingRetriever:
    """Google Embedding API retriever using gemini-embedding-001.

    Provides higher-quality semantic matching than TF-IDF at the cost of an
    API dependency. Corpus embeddings are computed lazily on first retrieval
    and cached for subsequent queries within the same session.

    Args:
        corpus: List of passages to index. Defaults to the built-in corpus.
        api_key: Google API key. Falls back to GOOGLE_API_KEY env var.
        model: Embedding model identifier.
    """

    def __init__(
        self,
        corpus: list[CorpusPassage] | None = None,
        api_key: str | None = None,
        model: str = "gemini-embedding-001",
    ) -> None:
        from google import genai

        resolved_key = api_key or os.environ.get("GOOGLE_API_KEY")
        if not resolved_key:
            raise ValueError(
                "Google API key required for embedding retriever. "
                "Set GOOGLE_API_KEY environment variable or pass api_key directly."
            )

        self._client = genai.Client(api_key=resolved_key)
        self._model = model
        self._corpus = corpus or CORPUS
        self._corpus_embeddings: np.ndarray | None = None

    def _embed_texts(self, texts: list[str]) -> np.ndarray:
        """Compute embeddings for a batch of texts via the Google API.

        Args:
            texts: Strings to embed.

        Returns:
            Array of shape (len(texts), embedding_dim).
        """
        result = self._client.models.embed_content(
            model=self._model,
            contents=texts,
        )
        return np.array([e.values for e in result.embeddings])

    def _ensure_corpus_embeddings(self) -> None:
        """Lazily compute and cache corpus embeddings on first use."""
        if self._corpus_embeddings is None:
            logger.info("Computing corpus embeddings via %s...", self._model)
            texts = [p.text for p in self._corpus]
            self._corpus_embeddings = self._embed_texts(texts)
            logger.info(
                "Cached %d corpus embeddings (dim=%d).",
                len(texts),
                self._corpus_embeddings.shape[1],
            )

    def retrieve(self, query: str, top_k: int = 5) -> RetrievalResult:
        """Retrieve top-k passages by embedding cosine similarity.

        Args:
            query: The search query.
            top_k: Number of passages to return.

        Returns:
            RetrievalResult with passages ranked by semantic similarity.
        """
        self._ensure_corpus_embeddings()

        query_embedding = self._embed_texts([query])
        similarities = cosine_similarity(
            query_embedding, self._corpus_embeddings
        ).flatten()

        top_k = min(top_k, len(self._corpus))
        top_indices = np.argsort(similarities)[::-1][:top_k]

        passages = [
            RetrievedPassage(
                passage=self._corpus[idx],
                score=float(similarities[idx]),
                rank=rank + 1,
            )
            for rank, idx in enumerate(top_indices)
        ]

        return RetrievalResult(query=query, passages=passages, method="embedding")
