"""
Agent State Definition for CogentSearch Phase 3 LangGraph Loop.
Represents the complete runtime memory of the self-correcting agentic RAG pipeline.
"""

from __future__ import annotations
from typing import TypedDict, List, Dict, Any, Optional
from pydantic import BaseModel, Field

from cogent.schemas.indexing import SearchResultChunk


class AgentState(TypedDict, total=False):
    """Runtime state dictionary passed between LangGraph nodes."""

    # User input query
    question: str

    # Rewritten/optimized search query
    rewritten_query: str

    # Chunks retrieved from Phase 2 Hybrid Search
    documents: List[SearchResultChunk]

    # Rewrite retry counter and maximum allowance before web fallback
    retry_count: int
    max_retries: int

    # Document grading judgment
    is_relevant: bool
    grade_reason: str

    # Web search fallback status and documents
    web_search_needed: bool
    web_documents: List[Dict[str, Any]]

    # Generated final answer
    generation: str

    # Extracted structured citations
    citations: List[Dict[str, Any]]

    # Audit execution trace of graph node traversal
    trace: List[str]

    # Multi-user tenant isolation & security/observability payloads
    tenant_id: Optional[str]
    security_events: List[str]
    claim_verification: Dict[str, Any]
    stage_telemetry: List[Dict[str, Any]]


class GradeResult(BaseModel):
    """Structured output schema for Document Grader LLM node."""

    binary_score: str = Field(
        description="Whether the retrieved chunks contain information relevant to answering the question: 'yes' or 'no'"
    )
    reasoning: str = Field(
        description="Explanation of why the chunks are or are not sufficient to answer the question"
    )


class RewriteResult(BaseModel):
    """Structured output schema for Query Rewriter LLM node."""

    optimized_query: str = Field(
        description="Search query optimized for dense semantic retrieval and keyword matching"
    )
    explanation: str = Field(
        description="Brief explanation of how the query was refined"
    )


class CitationItem(BaseModel):
    """Structured citation item linking claims to source document metadata."""

    source_file: str
    page_number: int
    modality_type: str
    citation_tag: str
    bounding_box: Optional[Dict[str, Any]] = None


class StructuredCitation(BaseModel):
    """Pydantic schema for an individual citation output via OpenAI function calling."""

    source_file: str = Field(description="Filename of the cited evidence, e.g. 'earnings_report.docx'")
    page_number: int = Field(description="Page or slide number of the cited evidence (1-indexed)")
    modality_type: str = Field(description="Type of evidence: 'Text', 'Table', or 'Image'")
    cited_claim: Optional[str] = Field(default=None, description="Specific factual claim or data point supported by this citation")
    bounding_box: Optional[Dict[str, Any]] = Field(default=None, description="Optional bounding box coordinates if available")


class GeneratorStructuredOutput(BaseModel):
    """Pydantic schema for Generator node enforcing structured JSON output via function calling."""

    answer: str = Field(
        description="Clear, comprehensive factual answer synthesizing retrieved evidence with citations appended in text like [Source: FileName, Page X, Type: Y]"
    )
    citations: List[StructuredCitation] = Field(
        default_factory=list,
        description="Structured JSON list of citations directly grounding the claims in the answer"
    )

