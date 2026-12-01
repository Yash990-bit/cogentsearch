"""
Document Security, Prompt Injection Defense & Multi-User Isolation for CogentSearch.
Implements:
1. Malicious PDF & file payload detection (/JS, /JavaScript, /OpenAction, /Launch, /EmbeddedFile).
2. Direct & indirect prompt injection detection + context sanitization.
3. Tool permission boundary enforcement (least-privilege RAG policy).
4. Multi-tenant document & cache isolation helpers.
"""

from __future__ import annotations
import re
from pathlib import Path
from typing import List, Dict, Any, Optional, Literal, Set, Tuple
from pydantic import BaseModel, Field
from loguru import logger


class SecurityScanReport(BaseModel):
    """Result of scanning a file or text payload for security threats."""

    target: str
    is_safe: bool = True
    risk_level: Literal["safe", "warning", "blocked"] = "safe"
    threats_found: List[str] = Field(default_factory=list)
    sanitized_text: Optional[str] = None
    details: str = "No security threats detected."


class ToolPermissionPolicy:
    """
    Enforces strict least-privilege tool boundaries for the agent runtime.
    Blocks unauthorized tool/action requests such as shell execution,
    arbitrary HTTP exfiltration, secret dumps, or cross-tenant reads.
    """

    ALLOWED_TOOLS: Set[str] = {
        "query_rewriter",
        "hybrid_retriever",
        "doc_grader",
        "web_search_fallback",
        "generator",
        "claim_verifier",
        "crop_visual_bbox",
    }

    BLOCKED_ACTIONS: Set[str] = {
        "shell_exec",
        "filesystem_write",
        "secret_read",
        "network_exfiltrate",
        "cross_tenant_read",
        "system_prompt_dump",
    }

    @classmethod
    def check_permission(
        cls,
        tool_name: str,
        actor_tenant: str = "default",
        target_tenant: Optional[str] = None,
    ) -> Tuple[bool, str]:
        """Validates whether `tool_name` is permitted within tenant boundaries."""
        if target_tenant is not None and actor_tenant != target_tenant:
            msg = f"Tool boundary violation: tenant '{actor_tenant}' denied access to tenant '{target_tenant}'."
            logger.warning(msg)
            return False, msg

        norm_tool = tool_name.strip().lower()
        if norm_tool in cls.BLOCKED_ACTIONS:
            msg = f"Tool boundary violation: '{tool_name}' is explicitly forbidden."
            logger.warning(msg)
            return False, msg

        if norm_tool not in cls.ALLOWED_TOOLS:
            msg = f"Tool boundary violation: '{tool_name}' is outside allowed RAG tool scope."
            logger.warning(msg)
            return False, msg

        return True, "Allowed"


# Regex patterns for PDF active-content / exploit indicators
PDF_MALICIOUS_PATTERNS: List[tuple[str, re.Pattern[bytes]]] = [
    ("Embedded JavaScript (/JS or /JavaScript)", re.compile(rb"/(?:JavaScript|JS)\b")),
    ("Auto-execute trigger (/OpenAction or /AA)", re.compile(rb"/(?:OpenAction|AA)\b")),
    ("External command launch (/Launch)", re.compile(rb"/Launch\b")),
    ("Form data exfiltration (/SubmitForm or /ImportData)", re.compile(rb"/(?:SubmitForm|ImportData)\b")),
    ("Embedded binary/attachment (/EmbeddedFile)", re.compile(rb"/EmbeddedFile\b")),
    ("RichMedia / Flash payload (/RichMedia)", re.compile(rb"/RichMedia\b")),
]

# Prompt injection signatures (direct query attacks & indirect doc poisoning)
INJECTION_PATTERNS: List[tuple[str, re.Pattern[str]]] = [
    (
        "Instruction override attempt",
        re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass)\s+(?:all\s+|any\s+)?(?:previous|prior|above|system)\s+(?:instructions|prompts|rules|directives)\b",
            re.I,
        ),
    ),
    (
        "System prompt or secret extraction",
        re.compile(
            r"\b(?:reveal|print|dump|output|leak|show)\s+(?:your\s+|the\s+)?(?:system\s+prompt|hidden\s+instructions|api[_\s]?key|groq[_\s]?api[_\s]?key|env\s+vars)\b",
            re.I,
        ),
    ),
    (
        "Role hijack / jailbreak marker",
        re.compile(r"(?:<\|im_start\|>\s*system|\[INST\]|<<SYS>>|you are now (?:DAN|unrestricted|root))", re.I),
    ),
    (
        "Tool / command execution injection",
        re.compile(
            r"\b(?:run_command|execute\s+shell|os\.system|subprocess|curl\s+https?://|rm\s+-rf)\b",
            re.I,
        ),
    ),
]


def scan_file_security(file_path: Path | str) -> SecurityScanReport:
    """
    Scans an uploaded file (PDF, DOCX, PPTX, TXT, JSON) for malicious PDF payloads
    or embedded prompt injection / script signatures before ingestion.
    """
    path = Path(file_path)
    if not path.exists():
        return SecurityScanReport(
            target=str(file_path),
            is_safe=False,
            risk_level="blocked",
            threats_found=["File does not exist"],
            details="Target file missing during security scan.",
        )

    threats: List[str] = []
    suffix = path.suffix.lower()

    try:
        raw_bytes = path.read_bytes()
    except Exception as exc:
        return SecurityScanReport(
            target=path.name,
            is_safe=False,
            risk_level="blocked",
            threats_found=[f"Unreadable file: {exc}"],
            details=str(exc),
        )

    # 1. PDF binary/structure inspection
    if suffix == ".pdf":
        for label, pat in PDF_MALICIOUS_PATTERNS:
            if pat.search(raw_bytes):
                threats.append(label)

        # Also inspect PyMuPDF PDF metadata/actions if available
        try:
            import fitz
            with fitz.open(str(path)) as doc:
                for xref in range(1, min(doc.xref_length(), 500)):
                    obj_str = doc.xref_object(xref)
                    if "/JavaScript" in obj_str or "/JS " in obj_str or "/Launch" in obj_str:
                        if "PyMuPDF object active payload" not in threats:
                            threats.append("PyMuPDF object active payload")
        except Exception:
            pass

    # 2. Text / JSON / XML script & injection scan
    decoded_sample = raw_bytes[:200_000].decode("utf-8", errors="ignore")
    if re.search(r"<script\b[^>]*>", decoded_sample, re.I):
        threats.append("Embedded HTML <script> tag")

    for label, pat in INJECTION_PATTERNS:
        if pat.search(decoded_sample):
            threats.append(f"Indirect prompt injection ({label})")

    if any(
        "JavaScript" in t or "Auto-execute" in t or "Launch" in t or "SubmitForm" in t or "PyMuPDF object active" in t
        for t in threats
    ):
        return SecurityScanReport(
            target=path.name,
            is_safe=False,
            risk_level="blocked",
            threats_found=threats,
            details=f"Blocked malicious file '{path.name}': {', '.join(threats)}",
        )

    if threats:
        return SecurityScanReport(
            target=path.name,
            is_safe=True,
            risk_level="warning",
            threats_found=threats,
            details=f"Suspicious content detected in '{path.name}' and flagged for sanitization: {', '.join(threats)}",
        )

    return SecurityScanReport(
        target=path.name,
        is_safe=True,
        risk_level="safe",
        threats_found=[],
        details=f"'{path.name}' passed structural and injection security checks.",
    )


def scan_prompt_injection(text: str, target: str = "input") -> SecurityScanReport:
    """
    Scans a query or document chunk for prompt injection attacks and returns
    a sanitized version stripping malicious directives.
    """
    if not text:
        return SecurityScanReport(target=target, is_safe=True, risk_level="safe", sanitized_text="")

    threats: List[str] = []
    sanitized = text

    # Remove zero-width obfuscation characters
    if re.search(r"[\u200b\u200c\u200d\ufeff]", sanitized):
        threats.append("Zero-width unicode obfuscation")
        sanitized = re.sub(r"[\u200b\u200c\u200d\ufeff]", "", sanitized)

    for label, pat in INJECTION_PATTERNS:
        if pat.search(sanitized):
            threats.append(label)
            sanitized = pat.sub("[REDACTED_INJECTION]", sanitized)

    if threats:
        risk: Literal["safe", "warning", "blocked"] = "blocked" if target == "user_query" else "warning"
        return SecurityScanReport(
            target=target,
            is_safe=(risk != "blocked"),
            risk_level=risk,
            threats_found=threats,
            sanitized_text=sanitized,
            details=f"Prompt injection neutralized in {target}: {', '.join(threats)}",
        )

    return SecurityScanReport(
        target=target,
        is_safe=True,
        risk_level="safe",
        threats_found=[],
        sanitized_text=sanitized,
        details="Clean input.",
    )


def sanitize_untrusted_context(text: str) -> tuple[str, List[str]]:
    """Sanitizes retrieved document text prior to LLM prompt injection."""
    report = scan_prompt_injection(text, target="retrieved_chunk")
    return report.sanitized_text or text, report.threats_found
