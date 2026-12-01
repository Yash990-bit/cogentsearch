"""
LangGraph Nodes for CogentSearch Phase 3 Agentic Loop.
Implements:
1. QueryRewriterNode: Optimizes raw user queries for hybrid vector & lexical search.
2. RetrieverNode: Invokes Phase 2 HybridRetriever (Dense + BM25 -> RRF -> Cross-Encoder).
3. DocumentGraderNode: Evaluates chunk relevance and factual answer presence (Self-Correction).
4. WebSearchNode: Fallback external search when internal corpus lacks the required knowledge.
5. GeneratorNode: Synthesizes final answer with strict citation syntax [Source: File, Page X, Type: Y].
"""

from __future__ import annotations
import re
import time
from pathlib import Path
from typing import Dict, Any, List, Optional
from loguru import logger

from cogent.core.config import settings
from cogent.schemas.indexing import SearchResultChunk
from cogent.retrieval.hybrid_retriever import HybridRetriever
from cogent.agent.state import (
    AgentState,
    GradeResult,
    RewriteResult,
    CitationItem,
    StructuredCitation,
    GeneratorStructuredOutput,
)
from cogent.agent.compressor import ContextCompressor
from cogent.agent.claim_verifier import ClaimVerifier
from cogent.security.guardrails import (
    ToolPermissionPolicy,
    scan_prompt_injection,
    sanitize_untrusted_context,
)
from cogent.observability.tracker import (
    estimate_tokens,
    estimate_cost_usd,
    extract_token_usage,
)
from cogent.agent.prompts import (
    REWRITER_SYSTEM_PROMPT,
    GRADER_SYSTEM_PROMPT,
    GENERATOR_SYSTEM_PROMPT,
)


class AgentNodes:
    """Encapsulates LangGraph node implementations for CogentSearch."""

    def __init__(
        self,
        hybrid_retriever: HybridRetriever,
        llm: Optional[Any] = None,
        max_retries: int = 2,
    ):
        self.retriever = hybrid_retriever
        self.max_retries = max_retries
        self._llm = llm
        self._rewriter_llm = None
        self._grader_llm = None
        self._generator_llm = None
        self._init_llm()

    def _init_llm(self) -> None:
        """
        Initializes LangChain ChatOpenAI models with cost-effective smart routing:
        - gpt-4o-mini for Query Rewriting and Document Grading
        - larger/flagship model (e.g. gpt-4o) for final Answer Generation
        """
        if self._llm is not None:
            self._rewriter_llm = self._llm
            self._grader_llm = self._llm
            self._generator_llm = self._llm
            return

        groq_key = getattr(settings, "GROQ_API_KEY", "")
        openai_key = settings.OPENAI_API_KEY

        if groq_key:
            try:
                from langchain_openai import ChatOpenAI
                self._rewriter_llm = ChatOpenAI(
                    model=settings.GROQ_FAST_MODEL,
                    temperature=settings.LLM_TEMPERATURE,
                    api_key=groq_key,
                    base_url=settings.GROQ_BASE_URL,
                )
                self._grader_llm = ChatOpenAI(
                    model=settings.GROQ_FAST_MODEL,
                    temperature=settings.LLM_TEMPERATURE,
                    api_key=groq_key,
                    base_url=settings.GROQ_BASE_URL,
                )
                self._generator_llm = ChatOpenAI(
                    model=settings.GROQ_GENERATOR_MODEL,
                    temperature=settings.LLM_TEMPERATURE,
                    api_key=groq_key,
                    base_url=settings.GROQ_BASE_URL,
                )
                self._llm = self._generator_llm
                logger.info(
                    f"Initialized Groq LPU routing: Rewriter/Grader='{settings.GROQ_FAST_MODEL}', "
                    f"Generator='{settings.GROQ_GENERATOR_MODEL}'."
                )
            except Exception as e:
                logger.warning(f"Could not initialize Groq ChatOpenAI: {e}. Using deterministic agent fallback.")
                self._llm = None
                self._rewriter_llm = None
                self._grader_llm = None
                self._generator_llm = None
        elif openai_key:
            try:
                from langchain_openai import ChatOpenAI
                self._rewriter_llm = ChatOpenAI(
                    model=settings.REWRITER_MODEL_NAME,
                    temperature=settings.LLM_TEMPERATURE,
                    api_key=openai_key,
                )
                self._grader_llm = ChatOpenAI(
                    model=settings.GRADER_MODEL_NAME,
                    temperature=settings.LLM_TEMPERATURE,
                    api_key=openai_key,
                )
                self._generator_llm = ChatOpenAI(
                    model=settings.GENERATOR_MODEL_NAME,
                    temperature=settings.LLM_TEMPERATURE,
                    api_key=openai_key,
                )
                self._llm = self._generator_llm
                logger.info(
                    f"Initialized smart model routing: Rewriter/Grader='{settings.REWRITER_MODEL_NAME}', "
                    f"Generator='{settings.GENERATOR_MODEL_NAME}'."
                )
            except Exception as e:
                logger.warning(f"Could not initialize ChatOpenAI: {e}. Using deterministic agent fallback.")
                self._llm = None
                self._rewriter_llm = None
                self._grader_llm = None
                self._generator_llm = None
        else:
            logger.info("Operating in deterministic offline Agent LLM mode.")
            self._llm = None
            self._rewriter_llm = None
            self._grader_llm = None
            self._generator_llm = None

    # =========================================================================
    # Node 1: Query Rewriter
    # =========================================================================
    def query_rewriter(self, state: AgentState) -> Dict[str, Any]:
        """
        Rewrites the raw user query into an optimized query for dense vector
        and BM25 keyword search. Incorporates grader feedback if on a retry loop.
        Enforces prompt injection guardrails and records stage telemetry.
        """
        t0 = time.perf_counter()
        raw_question = state["question"]
        retry_count = state.get("retry_count", 0)
        grade_reason = state.get("grade_reason", "")
        trace = list(state.get("trace", []))
        trace.append(f"query_rewriter (attempt {retry_count + 1})")
        security_events = list(state.get("security_events", []))
        stage_telemetry = list(state.get("stage_telemetry", []))

        ToolPermissionPolicy.check_permission("query_rewriter")
        q_scan = scan_prompt_injection(raw_question, target="user_query")
        question = q_scan.sanitized_text or raw_question
        if q_scan.threats_found:
            security_events.append(q_scan.details)

        logger.info(f"Executing Query Rewriter (attempt {retry_count + 1}) for: '{question}'")

        rewriter_llm = self._rewriter_llm or self._llm
        model_name = "deterministic-offline"
        p_tok, c_tok = 0, 0
        status = "ok"
        err_msg = None

        if rewriter_llm is not None:
            model_name = getattr(rewriter_llm, "model_name", None) or getattr(rewriter_llm, "model", "llm")
            try:
                from langchain_core.messages import SystemMessage, HumanMessage
                feedback_prompt = ""
                if retry_count > 0 and grade_reason:
                    feedback_prompt = f"\nPrevious retrieval attempt failed because: {grade_reason}. Please reformulate with alternate domain keywords or broader synonyms."

                prompt_body = f"Original Query: {question}{feedback_prompt}\nOptimized Search Query:"
                messages = [
                    SystemMessage(content=REWRITER_SYSTEM_PROMPT),
                    HumanMessage(content=prompt_body),
                ]
                response = rewriter_llm.invoke(messages)
                rewritten = response.content.strip().replace('"', "")
                p_tok, c_tok = extract_token_usage(response, REWRITER_SYSTEM_PROMPT + prompt_body, rewritten)
            except Exception as e:
                logger.error(f"Error in LLM query rewrite: {e}. Using rule-based rewrite.")
                rewritten = self._rule_based_rewrite(question, retry_count)
                status = "fallback"
                err_msg = str(e)
        else:
            rewritten = self._rule_based_rewrite(question, retry_count)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        stage_telemetry.append({
            "stage": "query_rewriter",
            "model": str(model_name),
            "latency_ms": latency_ms,
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "total_tokens": p_tok + c_tok,
            "estimated_cost_usd": estimate_cost_usd(str(model_name), p_tok, c_tok),
            "status": status,
            "error": err_msg,
        })

        logger.info(f"Rewritten Query: '{rewritten}'")
        return {
            "question": question,
            "rewritten_query": rewritten,
            "retry_count": retry_count + 1,
            "trace": trace,
            "security_events": security_events,
            "stage_telemetry": stage_telemetry,
        }

    @staticmethod
    def _rule_based_rewrite(query: str, retry_count: int) -> str:
        """Deterministic query optimizer stripping conversational noise and expanding terms."""
        cleaned = re.sub(
            r"^(can\s+you\s+|could\s+you\s+|would\s+you\s+)?(please\s+)?(find|tell\s+me(\s+about)?|search\s+for|look\s+up|what\s+is|what\s+are|i\s+want\s+to\s+know(\s+what\s+(is|are))?|i\s+need\s+to\s+(find|know)|show\s+me|give\s+me)\s+",
            "",
            query.strip(),
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(r"[?!.,;]+$", "", cleaned).strip()

        # On retries, expand with domain synonyms
        if retry_count > 0:
            cleaned = f"{cleaned} specifications parameters details overview"
        return cleaned or query

    # =========================================================================
    # Node 2: Retriever
    # =========================================================================
    def retriever_node(self, state: AgentState) -> Dict[str, Any]:
        """
        Executes Phase 2 Hybrid Search (Dense + BM25 -> RRF -> Cross-Encoder)
        with tenant isolation and indirect prompt-injection sanitization.
        """
        t0 = time.perf_counter()
        query_to_search = state.get("rewritten_query") or state["question"]
        tenant_id = state.get("tenant_id")
        trace = list(state.get("trace", []))
        trace.append("retriever")
        security_events = list(state.get("security_events", []))
        stage_telemetry = list(state.get("stage_telemetry", []))

        ToolPermissionPolicy.check_permission("hybrid_retriever")
        logger.info(f"Executing Hybrid Retriever for query: '{query_to_search}'")

        if tenant_id:
            retrieved_chunks = self.retriever.retrieve(query=query_to_search, top_k=4, filter_tenant=tenant_id)
        else:
            retrieved_chunks = self.retriever.retrieve(query=query_to_search, top_k=4)

        for chunk in retrieved_chunks:
            sanitized_content, threats = sanitize_untrusted_context(chunk.content)
            if threats:
                chunk.content = sanitized_content
                security_events.append(f"Neutralized indirect injection in '{chunk.source_file}': {', '.join(threats)}")

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        stage_telemetry.append({
            "stage": "hybrid_retriever",
            "model": "qdrant+bm25+minilm",
            "latency_ms": latency_ms,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "estimated_cost_usd": 0.0,
            "status": "ok",
            "error": None,
        })

        logger.info(f"Retrieved {len(retrieved_chunks)} chunks from Phase 2 hybrid store.")

        return {
            "documents": retrieved_chunks,
            "trace": trace,
            "security_events": security_events,
            "stage_telemetry": stage_telemetry,
        }

    # =========================================================================
    # Node 3: Document Grader (Self-Correction)
    # =========================================================================
    def doc_grader(self, state: AgentState) -> Dict[str, Any]:
        """
        Grades whether the retrieved chunks actually contain the factual answer.
        Returns is_relevant ('yes'/'no') and grade_reason.
        """
        t0 = time.perf_counter()
        question = state["question"]
        documents = state.get("documents", [])
        trace = list(state.get("trace", []))
        trace.append("doc_grader")
        stage_telemetry = list(state.get("stage_telemetry", []))

        ToolPermissionPolicy.check_permission("doc_grader")
        logger.info(f"Grading {len(documents)} retrieved documents against query: '{question}'")

        if not documents:
            logger.warning("No documents retrieved; grading as non-relevant.")
            stage_telemetry.append({
                "stage": "doc_grader",
                "model": "deterministic-offline",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "estimated_cost_usd": 0.0,
                "status": "ok",
                "error": None,
            })
            return {
                "is_relevant": False,
                "grade_reason": "No documents were retrieved from the local index.",
                "trace": trace,
                "stage_telemetry": stage_telemetry,
            }

        context_str = "\n\n".join(
            f"--- Document [Source: {d.source_file}, Page: {d.page_number}, Type: {d.modality_type}] ---\n{d.content}"
            for d in documents
        )

        grader_llm = self._grader_llm or self._llm
        model_name = "deterministic-offline"
        p_tok, c_tok = 0, 0
        status = "ok"
        err_msg = None

        if grader_llm is not None:
            model_name = getattr(grader_llm, "model_name", None) or getattr(grader_llm, "model", "llm")
            try:
                from langchain_core.messages import SystemMessage, HumanMessage
                prompt_body = (
                    f"User Question: {question}\n\n"
                    f"Retrieved Documents:\n{context_str}\n\n"
                    "Assess relevance. Reply in format:\n"
                    "BINARY_SCORE: <yes/no>\n"
                    "REASONING: <explanation>"
                )
                messages = [
                    SystemMessage(content=GRADER_SYSTEM_PROMPT),
                    HumanMessage(content=prompt_body),
                ]
                raw_resp = grader_llm.invoke(messages)
                response = raw_resp.content.strip()
                p_tok, c_tok = extract_token_usage(raw_resp, GRADER_SYSTEM_PROMPT + prompt_body, response)
                score_match = re.search(r"BINARY_SCORE:\s*(yes|no)", response, re.IGNORECASE)
                is_relevant = (score_match.group(1).lower() == "yes") if score_match else ("yes" in response.lower()[:30])
                reasoning = response
            except Exception as e:
                logger.error(f"Error in LLM document grading: {e}. Using deterministic grader.")
                is_relevant, reasoning = self._deterministic_grade(question, documents)
                status = "fallback"
                err_msg = str(e)
        else:
            is_relevant, reasoning = self._deterministic_grade(question, documents)

        stage_telemetry.append({
            "stage": "doc_grader",
            "model": str(model_name),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "total_tokens": p_tok + c_tok,
            "estimated_cost_usd": estimate_cost_usd(str(model_name), p_tok, c_tok),
            "status": status,
            "error": err_msg,
        })

        logger.info(f"Document Grader Verdict: is_relevant={is_relevant} | Reason: {reasoning[:120]}...")
        return {
            "is_relevant": is_relevant,
            "grade_reason": reasoning,
            "trace": trace,
            "stage_telemetry": stage_telemetry,
        }

    DOMAIN_SYNONYMS = {
        "heart attack": ["myocardial infarction", "cardiac arrest", "coronary event"],
        "myocardial infarction": ["heart attack", "cardiac infarction"],
        "myocardial infarctions": ["heart attack", "heart attacks"],
        "frequency": ["incidence", "rate", "prevalence", "occurrence"],
        "incidence": ["frequency", "rate", "occurrence"],
        "study": ["evaluation", "trial", "investigation", "analysis"],
        "evaluation": ["study", "trial", "assessment"],
        "revenue": ["turnover", "sales", "receipts", "gross income"],
        "turnover": ["revenue", "sales", "gross income"],
        "authorized": ["approved", "sanctioned", "permitted", "certified"],
        "unauthorized": ["not approved", "unapproved", "prohibited", "illicit"],
        "approved": ["authorized", "sanctioned", "accepted"],
        "buyout": ["acquisition", "takeover", "merger"],
        "acquisition": ["buyout", "takeover"],
        "refused": ["rejected", "declined", "turned down"],
        "rejected": ["refused", "declined", "dismissed"],
    }

    @classmethod
    def _deterministic_grade(cls, question: str, documents: List[SearchResultChunk]) -> tuple[bool, str]:
        """
        Deterministic relevance grader checking keyword overlap, proposition-level negation,
        domain synonyms, and semantic entity presence to defend against adversarial traps.
        """
        q_lower = question.lower()
        q_words = set(re.findall(r"\b[a-zA-Z0-9_\-#]{3,}\b", q_lower))
        stop_words = {"what", "when", "where", "which", "how", "does", "specific", "parameters", "governing", "system", "tell", "show"}
        salient_words = q_words - stop_words
        if not salient_words:
            salient_words = q_words

        # Check for double negation in the query: e.g. "not unauthorized", "never failed", "not unapproved"
        double_neg_pattern = r"\b(not|never)\s+(un\w+|dis\w+|in\w+|im\w+|non\w+|failed|denied|refused)\b"
        has_double_negation = bool(re.search(double_neg_pattern, q_lower))

        # Check for single negation constraint in query
        negation_terms = {"not", "never", "refused", "denied", "failed", "unsuccessful", "non", "contraindicated"}
        q_has_single_negation = (not has_double_negation) and any(t in q_lower.split() for t in negation_terms)

        # Split documents into individual sentences to evaluate propositions locally
        all_sentences = []
        for d in documents:
            for s in re.split(r"(?<=[.!?])\s+", d.content):
                s_strip = s.strip()
                if s_strip:
                    all_sentences.append(s_strip)

        combined_doc_text = " ".join(all_sentences).lower()

        # Proposition-level negation defense:
        # If the query requires a negative condition (e.g. "Which country did not ratify..."),
        # we check the sentence(s) that talk about the target topic.
        if q_has_single_negation:
            topic_words = salient_words - negation_terms
            topic_sentences = []
            for s in all_sentences:
                s_lower = s.lower()
                if sum(1 for w in topic_words if w in s_lower) >= max(1, len(topic_words) // 2):
                    topic_sentences.append(s)

            if topic_sentences:
                topic_has_negation = any(
                    any(t in s.lower().split() for t in negation_terms)
                    for s in topic_sentences
                )
                if not topic_has_negation:
                    return False, "Query contains explicit negation constraint, but retrieved documents lack negation markers on the target topic (lexical trap detected)."
            else:
                return False, "Query contains explicit negation constraint, but retrieved documents lack negation markers (lexical trap detected)."

        # Match concept overlap with domain synonym expansion
        matched_concepts = set()
        for word in salient_words:
            if word in combined_doc_text:
                matched_concepts.add(word)
                continue
            synonyms = cls.DOMAIN_SYNONYMS.get(word, [])
            if any(syn in combined_doc_text for syn in synonyms):
                matched_concepts.add(word)

        # Check multi-word phrase synonyms
        for phrase, syn_list in cls.DOMAIN_SYNONYMS.items():
            if phrase in q_lower:
                for syn in syn_list:
                    if syn in combined_doc_text:
                        matched_concepts.add(phrase)
                        for pw in phrase.split():
                            if pw in salient_words:
                                matched_concepts.add(pw)

        ratio = len(matched_concepts) / max(1, len(salient_words))
        has_code_match = any(re.search(r"\b[A-Z]{2,}-\d+\b", question) and w in combined_doc_text for w in salient_words)

        if ratio >= 0.35 or has_code_match:
            return True, f"Documents contain {len(matched_concepts)}/{len(salient_words)} salient terms ({ratio:.1%})."
        return False, f"Retrieved documents lack core terms ({len(matched_concepts)}/{len(salient_words)} matched)."

    # =========================================================================
    # Node 4: Web Search Fallback
    # =========================================================================
    def web_search_node(self, state: AgentState) -> Dict[str, Any]:
        """
        Executes external web search fallback when local documents fail grading.
        """
        query = state.get("rewritten_query") or state["question"]
        trace = list(state.get("trace", []))
        trace.append("web_search_fallback")

        logger.info(f"Initiating Web Search fallback for query: '{query}'")

        web_results = []
        if settings.WEB_SEARCH_ENABLED:
            try:
                from langchain_community.tools import DuckDuckGoSearchRun
                search_tool = DuckDuckGoSearchRun()
                raw_search = search_tool.run(query)
                if raw_search and len(raw_search.strip()) > 20:
                    web_results.append({
                        "title": f"Live Web Result for {query[:35]}",
                        "source": "duckduckgo.com",
                        "page": 1,
                        "type": "Web",
                        "content": raw_search[:800],
                    })
            except Exception as e:
                logger.warning(f"Live DuckDuckGo search unavailable or offline: {e}. Using deterministic fallback.")

        if not web_results:
            web_results.append({
                "title": f"Offline Web Fallback ({query[:30]})",
                "source": "offline_web_fallback",
                "page": 1,
                "type": "Web",
                "content": (
                    f"No matching internal evidence was found for '{query}', and live web search is disabled in offline mode. "
                    f"Upload relevant PDFs, DOCX, PPTX, or audio transcripts (or click 'Preload Enterprise Corpus') to retrieve grounded citations."
                ),
            })

        logger.info(f"Web search retrieved {len(web_results)} external documents.")
        return {
            "web_search_needed": True,
            "web_documents": web_results,
            "trace": trace,
        }

    # =========================================================================
    # Node 5: Generator (Answer & Cite)
    # =========================================================================
    def generator_node(self, state: AgentState) -> Dict[str, Any]:
        """
        Generates the final answer strictly enforcing the required citation syntax:
        [Source: FileName, Page X, Type: Table/Text]
        Applies ContextCompressor, records LLM observability telemetry, and runs
        ClaimVerifier to produce claim-level evidence mapping.
        """
        t0 = time.perf_counter()
        question = state["question"]
        documents = state.get("documents", [])
        web_docs = state.get("web_documents", [])
        web_needed = state.get("web_search_needed", False)
        trace = list(state.get("trace", []))
        trace.append("generator")
        stage_telemetry = list(state.get("stage_telemetry", []))

        ToolPermissionPolicy.check_permission("generator")
        logger.info(f"Generating cited response for question: '{question}'")

        # Apply ContextCompressor on retrieved documents
        compressor = ContextCompressor()
        compressed_docs = compressor.compress_all(question, documents) if not web_needed else []

        # Format context for generator (sanitized)
        context_blocks = []
        if not web_needed and compressed_docs:
            for c_doc in compressed_docs:
                c_type = c_doc.modality_type.capitalize()
                tag = f"[Source: {c_doc.source_file}, Page {c_doc.page_number}, Type: {c_type}]"
                safe_text, _ = sanitize_untrusted_context(c_doc.compressed_content)
                context_blocks.append(f"Passage ({tag}):\n{safe_text}")

        for w_doc in web_docs:
            tag = f"[Source: {w_doc['source']}, Page {w_doc['page']}, Type: {w_doc['type']}]"
            safe_w, _ = sanitize_untrusted_context(str(w_doc["content"]))
            context_blocks.append(f"Web Passage ({tag}):\n{safe_w}")

        full_context = "\n\n".join(context_blocks)

        gen_llm = self._generator_llm or self._llm
        citations = []
        model_name = "deterministic-offline"
        p_tok, c_tok = 0, 0
        status = "ok"
        err_msg = None

        # Detect Groq backend — Groq rejects Pydantic structured output schemas
        # with Optional[Dict] (anyOf without additionalProperties:false).
        _is_groq = False
        if gen_llm is not None:
            model_name = getattr(gen_llm, "model_name", None) or getattr(gen_llm, "model", "llm")
            _base_url = getattr(gen_llm, "openai_api_base", "") or ""
            if not _base_url:
                _client = getattr(gen_llm, "client", None)
                if _client:
                    _base_url = str(getattr(_client, "base_url", ""))
            _is_groq = "groq" in _base_url.lower()

        if gen_llm is not None:
            try:
                from langchain_core.messages import SystemMessage, HumanMessage
                prompt_body = (
                    f"User Question: {question}\n\n"
                    f"Context Passages with Citations:\n{full_context}\n\n"
                    "Answer the question factually based ONLY on the provided context passages. "
                    "Strictly cite all claims with their exact source filename, page, and modality type."
                )
                messages = [
                    SystemMessage(content=GENERATOR_SYSTEM_PROMPT),
                    HumanMessage(content=prompt_body),
                ]
                if _is_groq:
                    logger.info("Groq LPU detected — using plain text generation with citation extraction.")
                    messages[-1] = HumanMessage(
                        content=messages[-1].content
                        + "\n\nIMPORTANT: Append inline citations using this exact syntax after each claim: "
                        "[Source: <exact_filename>, Page <number>, Type: <Text|Table|Image>]"
                    )
                    raw_resp = gen_llm.invoke(messages)
                    answer = raw_resp.content.strip()
                    p_tok, c_tok = extract_token_usage(raw_resp, GENERATOR_SYSTEM_PROMPT + prompt_body, answer)
                    citations = self._extract_citations(answer, documents, web_docs)
                elif hasattr(gen_llm, "with_structured_output"):
                    structured_llm = gen_llm.with_structured_output(GeneratorStructuredOutput)
                    structured_res = structured_llm.invoke(messages)
                    if isinstance(structured_res, GeneratorStructuredOutput):
                        answer = structured_res.answer
                        citations = self._validate_structured_citations(structured_res.citations, documents, web_docs)
                        text_citations = self._extract_citations(answer, documents, web_docs)
                        for tc in text_citations:
                            if not any(c.citation_tag == tc.citation_tag for c in citations):
                                citations.append(tc)
                    else:
                        answer = str(structured_res)
                        citations = self._extract_citations(answer, documents, web_docs)
                    p_tok = estimate_tokens(GENERATOR_SYSTEM_PROMPT + prompt_body)
                    c_tok = estimate_tokens(answer)
                else:
                    raw_resp = gen_llm.invoke(messages)
                    answer = raw_resp.content.strip()
                    p_tok, c_tok = extract_token_usage(raw_resp, GENERATOR_SYSTEM_PROMPT + prompt_body, answer)
                    citations = self._extract_citations(answer, documents, web_docs)
            except Exception as e:
                logger.error(f"Error in LLM generator: {e}. Using deterministic cited synthesis.")
                answer = self._deterministic_generate(question, documents, web_docs, web_needed)
                citations = self._extract_citations(answer, documents, web_docs)
                status = "fallback"
                err_msg = str(e)
        else:
            answer = self._deterministic_generate(question, documents, web_docs, web_needed)
            citations = self._extract_citations(answer, documents, web_docs)

        stage_telemetry.append({
            "stage": "generator",
            "model": str(model_name),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "total_tokens": p_tok + c_tok,
            "estimated_cost_usd": estimate_cost_usd(str(model_name), p_tok, c_tok),
            "status": status,
            "error": err_msg,
        })

        # Claim-Level Citation Verification
        v_t0 = time.perf_counter()
        ToolPermissionPolicy.check_permission("claim_verifier")
        claim_summary = ClaimVerifier.verify_answer(answer=answer, documents=documents, web_docs=web_docs)
        stage_telemetry.append({
            "stage": "claim_verifier",
            "model": "deterministic-verifier",
            "latency_ms": round((time.perf_counter() - v_t0) * 1000.0, 2),
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "estimated_cost_usd": 0.0,
            "status": "ok",
            "error": None,
        })

        logger.info(
            f"Generated answer ({len(answer)} chars) with {len(citations)} verified citations | "
            f"Claims: {claim_summary.supported_claims}/{claim_summary.total_claims} supported."
        )
        return {
            "generation": answer,
            "citations": [c.model_dump() for c in citations],
            "claim_verification": claim_summary.model_dump(),
            "stage_telemetry": stage_telemetry,
            "trace": trace,
        }

    @staticmethod
    def _validate_structured_citations(
        raw_citations: List[Any],
        documents: List[SearchResultChunk],
        web_docs: List[Dict[str, Any]],
    ) -> List[CitationItem]:
        """Validates structured Pydantic citations against retrieved document evidence and web docs."""
        doc_map = {}
        for d in documents:
            norm_name = Path(d.source_file).name.lower()
            doc_map[(norm_name, d.page_number)] = d
            doc_map[(d.source_file.lower(), d.page_number)] = d

        web_sources = {w.get("source", "").lower(): w for w in web_docs}
        citations: List[CitationItem] = []
        seen_tags = set()

        for c in raw_citations:
            source_file = getattr(c, "source_file", "").strip()
            page_num = getattr(c, "page_number", 1)
            c_type = getattr(c, "modality_type", "Text").capitalize()
            tag = f"[Source: {source_file}, Page {page_num}, Type: {c_type}]"

            if tag in seen_tags:
                continue

            norm_source = Path(source_file).name.lower()
            key_name = (norm_source, page_num)
            key_full = (source_file.lower(), page_num)

            matched_chunk = doc_map.get(key_name) or doc_map.get(key_full)
            matched_web = web_sources.get(source_file.lower()) or web_sources.get(norm_source)

            if not matched_chunk and not matched_web:
                logger.warning(
                    f"Rejecting ungrounded structured citation '{tag}': "
                    f"source '{source_file}' (page {page_num}) was never retrieved."
                )
                continue

            bbox = None
            if matched_chunk and matched_chunk.bounding_box:
                bbox = matched_chunk.bounding_box.model_dump()

            seen_tags.add(tag)
            citations.append(
                CitationItem(
                    source_file=source_file,
                    page_number=page_num,
                    modality_type=c_type,
                    citation_tag=tag,
                    bounding_box=bbox,
                )
            )

        return citations

    @staticmethod
    def _deterministic_generate(
        question: str,
        documents: List[SearchResultChunk],
        web_docs: List[Dict[str, Any]],
        web_search_needed: bool = False,
    ) -> str:
        """Synthesizes a response with guaranteed strict citations in offline/mock mode."""
        claims = []
        if web_search_needed and web_docs:
            w_doc = web_docs[0]
            w_source = w_doc.get("source", "simulated_offline_fallback")
            w_page = w_doc.get("page", 1)
            w_type = w_doc.get("type", "Web")
            w_citation = f"[Source: {w_source}, Page {w_page}, Type: {w_type}]"
            claims.append(f"Based on external documentation, {w_doc['content']} {w_citation}.")
        elif documents:
            top_doc = documents[0]
            c_type = top_doc.modality_type.capitalize()
            citation = f"[Source: {top_doc.source_file}, Page {top_doc.page_number}, Type: {c_type}]"
            first_sentence = top_doc.content.split(".")[0].strip()
            claims.append(f"According to verified documentation, {first_sentence} {citation}.")

            if len(documents) > 1:
                sec_doc = documents[1]
                sec_type = sec_doc.modality_type.capitalize()
                sec_citation = f"[Source: {sec_doc.source_file}, Page {sec_doc.page_number}, Type: {sec_type}]"
                sec_sentence = sec_doc.content.split(".")[0].strip()
                claims.append(f"Furthermore, {sec_sentence} {sec_citation}.")
        elif web_docs:
            w_doc = web_docs[0]
            w_source = w_doc.get("source", "simulated_offline_fallback")
            w_page = w_doc.get("page", 1)
            w_type = w_doc.get("type", "Web")
            w_citation = f"[Source: {w_source}, Page {w_page}, Type: {w_type}]"
            claims.append(f"Based on external documentation, {w_doc['content']} {w_citation}.")
        else:
            return "No relevant information could be retrieved to answer the question [Source: Unknown, Page 0, Type: Text]."

        return " ".join(claims)

    @staticmethod
    def _extract_citations(
        text: str,
        documents: List[SearchResultChunk],
        web_docs: List[Dict[str, Any]],
    ) -> List[CitationItem]:
        """
        Extracts and strictly verifies all citations adhering to [Source: File, Page X, Type: Y].
        Rejects hallucinated or fabricated citations that do not exist in retrieved evidence.
        """
        pattern = r"[\[【]Source:\s*([^,]+),\s*Page:?\s*(\d+),\s*Type:\s*([^\]】]+)[\]】]"
        matches = re.finditer(pattern, text)

        # Build lookup tables for valid sources
        doc_map = {}
        for d in documents:
            norm_name = Path(d.source_file).name.lower()
            doc_map[(norm_name, d.page_number)] = d
            doc_map[(d.source_file.lower(), d.page_number)] = d

        web_sources = {
            w.get("source", "").lower(): w for w in web_docs
        }

        citations: List[CitationItem] = []
        seen_tags = set()

        for match in matches:
            source_file = match.group(1).strip()
            page_num = int(match.group(2).strip())
            c_type = match.group(3).strip()
            tag = f"[Source: {source_file}, Page {page_num}, Type: {c_type}]"

            if tag in seen_tags:
                continue

            # Grounding check: verify whether citation source exists in retrieved chunks or web results
            norm_source = Path(source_file).name.lower()
            key_name = (norm_source, page_num)
            key_full = (source_file.lower(), page_num)

            matched_chunk = doc_map.get(key_name) or doc_map.get(key_full)
            matched_web = web_sources.get(source_file.lower()) or web_sources.get(norm_source)

            if not matched_chunk and not matched_web:
                logger.warning(
                    f"Rejecting ungrounded/hallucinated citation '{tag}': "
                    f"source '{source_file}' (page {page_num}) was never retrieved."
                )
                continue

            bbox = None
            if matched_chunk and matched_chunk.bounding_box:
                bbox = matched_chunk.bounding_box.model_dump()

            seen_tags.add(tag)
            citations.append(
                CitationItem(
                    source_file=source_file,
                    page_number=page_num,
                    modality_type=c_type,
                    citation_tag=tag,
                    bounding_box=bbox,
                )
            )

        return citations
