"""
Quantitative RAG Evaluation & Baseline Comparison Harness for CogentSearch.
Computes:
- Recall@K (K=1, 3, 4/K)
- Mean Reciprocal Rank (MRR)
- Normalized Discounted Cumulative Gain (nDCG@K)
- Faithfulness & Answer Correctness
- Baseline Comparisons: Dense-Only vs BM25-Only vs Hybrid RRF vs Hybrid + Cross-Encoder
- Query-Wise Failure Analysis
"""

from __future__ import annotations
import math
import re
import time
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field

from cogent.schemas.indexing import IndexedDocument, SearchResultChunk
from cogent.vectorstore.qdrant_store import QdrantVectorStore
from cogent.retrieval.bm25_retriever import BM25Retriever
from cogent.retrieval.hybrid_retriever import HybridRetriever
from cogent.agent.claim_verifier import ClaimVerifier
from cogent.agent.nodes import AgentNodes


# ==============================================================================
# STANDARD IR & GENERATION METRICS
# ==============================================================================
def compute_recall_at_k(retrieved_sources: List[str], expected_sources: List[str], k: int) -> float:
    """Computes Recall@K over expected relevant document filenames."""
    if not expected_sources:
        return 0.0
    top_k = set(s.lower() for s in retrieved_sources[:k])
    expected = set(s.lower() for s in expected_sources)
    hits = len(top_k & expected)
    return round(hits / len(expected), 4)


def compute_reciprocal_rank(retrieved_sources: List[str], expected_sources: List[str]) -> float:
    """Computes Reciprocal Rank (1/rank of first relevant hit, or 0.0 on miss)."""
    expected = set(s.lower() for s in expected_sources)
    for rank, src in enumerate(retrieved_sources, start=1):
        if src.lower() in expected:
            return round(1.0 / rank, 4)
    return 0.0


def compute_ndcg_at_k(retrieved_sources: List[str], expected_sources: List[str], k: int) -> float:
    """Computes Normalized Discounted Cumulative Gain (nDCG@K) with binary relevance."""
    expected = set(s.lower() for s in expected_sources)
    if not expected:
        return 0.0

    dcg = 0.0
    seen = set()
    for rank, src in enumerate(retrieved_sources[:k], start=1):
        s_low = src.lower()
        rel = 1.0 if (s_low in expected and s_low not in seen) else 0.0
        if rel > 0:
            seen.add(s_low)
        dcg += rel / math.log2(rank + 1)

    ideal_hits = min(len(expected), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    if idcg == 0.0:
        return 0.0
    return round(dcg / idcg, 4)


def compute_answer_correctness(answer: str, ground_truth: str) -> float:
    """
    Computes deterministic Answer Correctness (0.0 - 1.0) combining token F1
    against ground truth and numeric/code recall.
    """
    if not answer or not ground_truth:
        return 0.0

    clean_ans = re.sub(r"[\[【]Source:[^\n\]】]+[\]】]", "", answer).lower()
    stop = {"the", "and", "for", "with", "that", "this", "from", "was", "were", "are", "is", "in", "of", "to", "on", "a", "an"}
    ans_toks = set(re.findall(r"\b[a-z0-9][a-z0-9.%$-]{1,}\b", clean_ans)) - stop
    gt_toks = set(re.findall(r"\b[a-z0-9][a-z0-9.%$-]{1,}\b", ground_truth.lower())) - stop

    if not gt_toks or not ans_toks:
        return 0.0

    overlap = len(ans_toks & gt_toks)
    precision = overlap / len(ans_toks)
    recall = overlap / len(gt_toks)
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = (2 * precision * recall) / (precision + recall)

    # Weight recall higher when the answer also provides surrounding citation context
    blended = 0.65 * recall + 0.35 * f1
    return round(min(1.0, blended), 4)


def compute_faithfulness(answer: str, retrieved_chunks: List[SearchResultChunk]) -> float:
    """Computes faithfulness via ClaimVerifier support rate."""
    if not answer or not retrieved_chunks:
        return 0.0
    summary = ClaimVerifier.verify_answer(answer=answer, documents=retrieved_chunks)
    if summary.total_claims == 0:
        return 0.0
    return summary.support_rate


# ==============================================================================
# SCHEMAS FOR DASHBOARD & API
# ==============================================================================
class QueryEvalResult(BaseModel):
    id: int
    category: str
    question: str
    expected_doc: str
    retrieved_docs: List[str]
    hit_rank: Optional[int] = None
    recall_at_k: float
    mrr: float
    ndcg_at_k: float
    faithfulness: float
    answer_correctness: float
    latency_ms: float
    status: str  # PASS | LOW_RANK | MISS | LOW_FAITHFULNESS
    failure_reason: Optional[str] = None


class BaselineSummary(BaseModel):
    strategy: str
    k: int
    recall_at_k: float
    mrr: float
    ndcg_at_k: float
    avg_faithfulness: float
    avg_answer_correctness: float
    avg_latency_ms: float
    failures: int


class EvaluationSuiteReport(BaseModel):
    total_queries: int
    k: int
    baselines: List[BaselineSummary]
    query_breakdown: List[QueryEvalResult]
    failure_cases: List[QueryEvalResult]
    generated_in_ms: float


# ==============================================================================
# BASELINE RUNNER
# ==============================================================================
def _rrf_only(
    dense_results: List[SearchResultChunk],
    bm25_results: List[SearchResultChunk],
    k_const: int = 60,
    top_k: int = 4,
) -> List[SearchResultChunk]:
    """Reciprocal Rank Fusion baseline without Cross-Encoder reranking."""
    rrf_map: Dict[str, Dict[str, Any]] = {}
    for rank, res in enumerate(dense_results, start=1):
        rrf_map.setdefault(res.chunk_id, {"chunk": res, "score": 0.0})
        rrf_map[res.chunk_id]["score"] += 1.0 / (k_const + rank)
    for rank, res in enumerate(bm25_results, start=1):
        rrf_map.setdefault(res.chunk_id, {"chunk": res, "score": 0.0})
        rrf_map[res.chunk_id]["score"] += 1.0 / (k_const + rank)
    sorted_items = sorted(rrf_map.values(), key=lambda x: x["score"], reverse=True)
    return [item["chunk"] for item in sorted_items[:top_k]]


def run_evaluation_suite(k: int = 4) -> EvaluationSuiteReport:
    """
    Runs the full quantitative benchmark across 4 retrieval baselines on the
    10-query multimodal corpus and returns metrics + query-wise failure analysis.
    """
    from scripts.evaluate_ragas import BENCHMARK_QA_PAIRS, build_evaluation_corpus

    suite_t0 = time.perf_counter()
    corpus: List[IndexedDocument] = build_evaluation_corpus()

    qdrant = QdrantVectorStore(in_memory=True, collection_name="col_benchmark_suite")
    bm25 = BM25Retriever()
    hybrid = HybridRetriever(qdrant_store=qdrant, bm25_retriever=bm25)
    hybrid.index_documents(corpus)

    strategies = [
        "Dense-Only (Qdrant)",
        "BM25-Only (Lexical)",
        "Hybrid RRF (k=60)",
        "Hybrid RRF + Cross-Encoder",
    ]

    baselines: List[BaselineSummary] = []
    primary_breakdown: List[QueryEvalResult] = []

    for strategy in strategies:
        per_query: List[QueryEvalResult] = []
        for item in BENCHMARK_QA_PAIRS:
            q = item["question"]
            gt = item["ground_truth"]
            expected = item["target_doc"]

            t0 = time.perf_counter()
            if strategy == "Dense-Only (Qdrant)":
                chunks = qdrant.search_dense(q, top_k=k)
            elif strategy == "BM25-Only (Lexical)":
                chunks = bm25.search_bm25(q, top_k=k)
            elif strategy == "Hybrid RRF (k=60)":
                dense_c = qdrant.search_dense(q, top_k=20)
                bm25_c = bm25.search_bm25(q, top_k=20)
                chunks = _rrf_only(dense_c, bm25_c, k_const=60, top_k=k)
            else:
                chunks = hybrid.retrieve(q, top_k=k)

            answer = AgentNodes._deterministic_generate(q, chunks, [], web_search_needed=False)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            retrieved_sources = [c.source_file for c in chunks]
            rec_k = compute_recall_at_k(retrieved_sources, [expected], k=k)
            rr = compute_reciprocal_rank(retrieved_sources, [expected])
            ndcg = compute_ndcg_at_k(retrieved_sources, [expected], k=k)
            faith = compute_faithfulness(answer, chunks)
            correctness = compute_answer_correctness(answer, gt)

            hit_rank = None
            for r_idx, src in enumerate(retrieved_sources, start=1):
                if src.lower() == expected.lower():
                    hit_rank = r_idx
                    break

            status = "PASS"
            failure_reason = None
            if hit_rank is None:
                status = "MISS"
                failure_reason = f"Expected '{expected}' not found in Top-{k} ({retrieved_sources})."
            elif faith < 0.7:
                status = "LOW_FAITHFULNESS"
                failure_reason = f"Claim faithfulness {faith:.0%} fell below 70% threshold."
            elif hit_rank > 1:
                status = "LOW_RANK"
                failure_reason = f"Target '{expected}' ranked at position #{hit_rank} instead of #1."

            per_query.append(
                QueryEvalResult(
                    id=item["id"],
                    category=item["category"],
                    question=q,
                    expected_doc=expected,
                    retrieved_docs=retrieved_sources,
                    hit_rank=hit_rank,
                    recall_at_k=rec_k,
                    mrr=rr,
                    ndcg_at_k=ndcg,
                    faithfulness=faith,
                    answer_correctness=correctness,
                    latency_ms=latency_ms,
                    status=status,
                    failure_reason=failure_reason,
                )
            )

        n = max(1, len(per_query))
        baselines.append(
            BaselineSummary(
                strategy=strategy,
                k=k,
                recall_at_k=round(sum(x.recall_at_k for x in per_query) / n, 4),
                mrr=round(sum(x.mrr for x in per_query) / n, 4),
                ndcg_at_k=round(sum(x.ndcg_at_k for x in per_query) / n, 4),
                avg_faithfulness=round(sum(x.faithfulness for x in per_query) / n, 4),
                avg_answer_correctness=round(sum(x.answer_correctness for x in per_query) / n, 4),
                avg_latency_ms=round(sum(x.latency_ms for x in per_query) / n, 2),
                failures=sum(1 for x in per_query if x.status != "PASS"),
            )
        )

        if strategy == "Hybrid RRF + Cross-Encoder":
            primary_breakdown = per_query

    failure_cases = [q for q in primary_breakdown if q.status != "PASS"]
    total_ms = round((time.perf_counter() - suite_t0) * 1000.0, 2)

    return EvaluationSuiteReport(
        total_queries=len(BENCHMARK_QA_PAIRS),
        k=k,
        baselines=baselines,
        query_breakdown=primary_breakdown,
        failure_cases=failure_cases,
        generated_in_ms=total_ms,
    )
