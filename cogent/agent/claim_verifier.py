"""
Claim-Level Citation Verification Engine for CogentSearch.
Maps every factual claim in a synthesized answer back to retrieved document
evidence, validates citation tags, extracts highlighted evidence spans, and
flags unsupported or ungrounded claims.
"""

from __future__ import annotations
import re
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Literal
from pydantic import BaseModel, Field

from cogent.schemas.indexing import SearchResultChunk


CITATION_PATTERN = re.compile(
    r"[\[【]Source:\s*([^,]+),\s*Page:?\s*(\d+),\s*Type:\s*([^\]】]+)[\]】]"
)


class ClaimVerificationItem(BaseModel):
    """Verification verdict for a single atomic claim in the generated answer."""

    claim_index: int
    claim_text: str
    status: Literal["supported", "partial", "unsupported"]
    cited_source: Optional[str] = None
    cited_page: Optional[int] = None
    cited_modality: Optional[str] = None
    citation_valid: bool = False
    matched_source: Optional[str] = None
    matched_page: Optional[int] = None
    matched_chunk_id: Optional[str] = None
    evidence_highlight: Optional[str] = None
    support_score: float = Field(default=0.0, ge=0.0, le=1.0)
    warning: Optional[str] = None


class ClaimVerificationSummary(BaseModel):
    """Aggregate claim-level verification report for an answer."""

    total_claims: int = 0
    supported_claims: int = 0
    partial_claims: int = 0
    unsupported_claims: int = 0
    support_rate: float = 0.0
    warnings: List[str] = Field(default_factory=list)
    claims: List[ClaimVerificationItem] = Field(default_factory=list)


class ClaimVerifier:
    """
    Deterministic, zero-key claim-level verification engine.
    Decomposes answers into claims, validates inline citations against retrieved
    chunks, highlights best-matching evidence sentences, and flags unsupported claims.
    """

    STOP_WORDS = {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
        "have", "has", "had", "been", "into", "over", "under", "about", "according",
        "verified", "documentation", "furthermore", "based", "external", "report",
        "shows", "show", "states", "state", "also", "while", "during", "across",
    }

    @classmethod
    def split_claims(cls, answer: str) -> List[str]:
        """Splits a generated answer into checkable factual statements/claims."""
        if not answer or not answer.strip():
            return []

        # Normalize markdown bullet points into separate lines before sentence splitting
        lines = []
        for raw_line in answer.splitlines():
            cleaned = re.sub(r"^\s*(?:[-*]|\d+\.)\s+", "", raw_line).strip()
            if cleaned and not cleaned.startswith("|---") and not cleaned.startswith("#"):
                lines.append(cleaned)

        claims: List[str] = []
        for line in lines:
            # Handle markdown table rows cleanly as individual claims
            if line.startswith("|") and line.endswith("|"):
                if not re.match(r"^\|[\s\-:|]+\|$", line):
                    claims.append(line)
                continue

            # Split line on sentence boundaries, avoiding splitting inside decimals or [Source: ...]
            parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\[【\"'])", line)
            for part in parts:
                p = part.strip()
                if len(p) < 12:
                    continue
                # Skip meta-disclaimers like "No discussion of X was found."
                if re.search(r"\b(does not contain|no relevant information|not mentioned)\b", p, re.I):
                    continue
                claims.append(p)

        return claims

    @classmethod
    def _tokenize(cls, text: str) -> set[str]:
        cleaned = CITATION_PATTERN.sub("", text).lower()
        tokens = set(re.findall(r"\b[a-z0-9][a-z0-9.%$-]{1,}\b", cleaned))
        return tokens - cls.STOP_WORDS

    @classmethod
    def _best_evidence_sentence(
        cls,
        claim_tokens: set[str],
        content: str,
    ) -> Tuple[float, str]:
        """Finds the best matching sentence/row inside a chunk and returns (score, quote)."""
        if not claim_tokens or not content:
            return 0.0, ""

        # Split chunk into sentences or table rows
        candidates = [
            seg.strip()
            for seg in re.split(r"(?<=[.!?])\s+|\n+", content)
            if seg.strip() and not re.match(r"^\|[\s\-:|]+\|$", seg.strip())
        ]
        if not candidates:
            candidates = [content.strip()]

        best_score = 0.0
        best_quote = candidates[0]
        for cand in candidates:
            cand_tokens = cls._tokenize(cand)
            if not cand_tokens:
                continue
            overlap = len(claim_tokens & cand_tokens)
            # Recall over claim tokens (how much of the claim is grounded in this evidence)
            score = overlap / max(1, len(claim_tokens))
            # Boost exact numeric/code matches (e.g., $48.5, 42ms, FIN-10, 128%)
            claim_nums = set(re.findall(r"(?:\$?\d+(?:\.\d+)?%?|[A-Z]{2,}-\d+)", " ".join(claim_tokens), re.I))
            if claim_nums:
                cand_lower = cand.lower()
                num_hits = sum(1 for n in claim_nums if n.lower() in cand_lower)
                if num_hits == len(claim_nums):
                    score = min(1.0, score + 0.25)
                elif num_hits == 0 and len(claim_nums) >= 2:
                    score *= 0.65

            if score > best_score:
                best_score = score
                best_quote = cand

        return round(min(1.0, best_score), 4), best_quote[:280]

    @classmethod
    def verify_answer(
        cls,
        answer: str,
        documents: List[SearchResultChunk],
        web_docs: Optional[List[Dict[str, Any]]] = None,
    ) -> ClaimVerificationSummary:
        """
        Verifies each factual claim in `answer` against retrieved chunks and web docs.
        Produces per-claim evidence mapping, citation validity, evidence highlights,
        and unsupported-claim warnings.
        """
        web_docs = web_docs or []
        raw_claims = cls.split_claims(answer)
        if not raw_claims:
            return ClaimVerificationSummary()

        # Lookup table for grounded citation validation
        doc_map: Dict[Tuple[str, int], SearchResultChunk] = {}
        for d in documents:
            doc_map[(Path(d.source_file).name.lower(), d.page_number)] = d
            doc_map[(d.source_file.lower(), d.page_number)] = d
        web_map = {str(w.get("source", "")).lower(): w for w in web_docs}

        verified_items: List[ClaimVerificationItem] = []
        warnings: List[str] = []

        for idx, claim_text in enumerate(raw_claims, start=1):
            claim_tokens = cls._tokenize(claim_text)
            matches = list(CITATION_PATTERN.finditer(claim_text))

            cited_source = None
            cited_page = None
            cited_modality = None
            citation_valid = False
            best_score = 0.0
            best_quote = None
            matched_source = None
            matched_page = None
            matched_chunk_id = None

            if matches:
                # Validate inline citation(s) on this claim
                m = matches[0]
                cited_source = m.group(1).strip()
                cited_page = int(m.group(2).strip())
                cited_modality = m.group(3).strip()
                norm_cited = Path(cited_source).name.lower()

                target_chunk = doc_map.get((norm_cited, cited_page)) or doc_map.get((cited_source.lower(), cited_page))
                target_web = web_map.get(cited_source.lower()) or web_map.get(norm_cited)

                if target_chunk is not None:
                    citation_valid = True
                    best_score, best_quote = cls._best_evidence_sentence(claim_tokens, target_chunk.content)
                    matched_source = target_chunk.source_file
                    matched_page = target_chunk.page_number
                    matched_chunk_id = target_chunk.chunk_id
                elif target_web is not None:
                    citation_valid = True
                    best_score, best_quote = cls._best_evidence_sentence(claim_tokens, str(target_web.get("content", "")))
                    matched_source = str(target_web.get("source", cited_source))
                    matched_page = int(target_web.get("page", 1))
                    matched_chunk_id = "web_fallback"

            # If no valid cited chunk matched yet, search across all retrieved chunks
            if not citation_valid or best_score < 0.25:
                for d in documents:
                    score, quote = cls._best_evidence_sentence(claim_tokens, d.content)
                    if score > best_score:
                        best_score = score
                        best_quote = quote
                        matched_source = d.source_file
                        matched_page = d.page_number
                        matched_chunk_id = d.chunk_id
                for w in web_docs:
                    score, quote = cls._best_evidence_sentence(claim_tokens, str(w.get("content", "")))
                    if score > best_score:
                        best_score = score
                        best_quote = quote
                        matched_source = str(w.get("source", "web"))
                        matched_page = int(w.get("page", 1))
                        matched_chunk_id = "web_fallback"

            warning = None
            if cited_source and not citation_valid:
                status: Literal["supported", "partial", "unsupported"] = "unsupported"
                warning = f"Claim {idx} cites unretrieved source '{cited_source}' (p.{cited_page})."
            elif best_score >= 0.45 and (citation_valid or matched_chunk_id is not None):
                status = "supported"
                if not cited_source:
                    warning = f"Claim {idx} is grounded in {matched_source} (p.{matched_page}) but lacks an inline citation tag."
            elif best_score >= 0.22 and matched_chunk_id is not None:
                status = "partial"
                warning = f"Claim {idx} has partial lexical/numeric support ({best_score:.0%}) in {matched_source}."
            else:
                status = "unsupported"
                warning = f"Unsupported claim {idx}: no sufficient evidence found in retrieved context."

            if warning:
                warnings.append(warning)

            verified_items.append(
                ClaimVerificationItem(
                    claim_index=idx,
                    claim_text=CITATION_PATTERN.sub("", claim_text).strip(),
                    status=status,
                    cited_source=cited_source,
                    cited_page=cited_page,
                    cited_modality=cited_modality,
                    citation_valid=citation_valid,
                    matched_source=matched_source,
                    matched_page=matched_page,
                    matched_chunk_id=matched_chunk_id,
                    evidence_highlight=best_quote,
                    support_score=best_score,
                    warning=warning,
                )
            )

        supported = sum(1 for c in verified_items if c.status == "supported")
        partial = sum(1 for c in verified_items if c.status == "partial")
        unsupported = sum(1 for c in verified_items if c.status == "unsupported")
        total = len(verified_items)
        support_rate = round((supported + 0.5 * partial) / max(1, total), 4)

        return ClaimVerificationSummary(
            total_claims=total,
            supported_claims=supported,
            partial_claims=partial,
            unsupported_claims=unsupported,
            support_rate=support_rate,
            warnings=warnings,
            claims=verified_items,
        )
