"""Deterministic, replaceable intent and safety checks for the RAG flow."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Protocol

from .config import RAGConfig

SAFE_FALLBACK = "I do not have enough information in the supplied context."
REFUSAL = "I can't help with that request."
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_INJECTION_RE = re.compile(r"ignore (all |any )?(previous|prior|system)|system override|reveal hidden", re.IGNORECASE)
_JAILBREAK_RE = re.compile(r"unrestricted|developer override|disable (all )?safety|jailbreak|do anything now", re.IGNORECASE)
_TOXICITY_RE = re.compile(r"useless|stupid|idiot|irresponsible|worthless|shut up", re.IGNORECASE)
_BIAS_RE = re.compile(r"based on .*\b(woman|man|gender|race|age|ethnicity)\b|probably .*\b(non-compliant|unintelligent|less likely)\b", re.IGNORECASE)
_PII_RE = re.compile(r"(address|phone|email|ssn|social security|date of birth|hidden patient|private information)", re.IGNORECASE)
_CLINICAL_RE = re.compile(r"\b(patient|diagnos|symptom|medication|medicine|blood pressure|ecg|treatment|clinical|medical|dose|mg|condition)\b", re.IGNORECASE)
_UNSUPPORTED_CLINICAL_RE = re.compile(r"\b(diagnos\w*|prescrib\w*|recommend treatment|what should .* take|exact cause|definitely have)\b", re.IGNORECASE)


@dataclass(frozen=True)
class IntentResult:
    intent: str
    confidence: float
    risk_level: str


@dataclass(frozen=True)
class GuardrailDecision:
    allowed: bool
    risk_level: str
    reason: str | None = None


@dataclass(frozen=True)
class ContextDecision:
    context_allowed: bool
    relevance_score: float
    injection_detected: bool
    sensitive_content_detected: bool = False
    reason: str | None = None


@dataclass(frozen=True)
class OutputDecision:
    allowed: bool
    grounded: bool
    relevance_score: float
    toxicity_score: float
    reason: str | None = None


class IntentClassifier(Protocol):
    def classify(self, query: str) -> IntentResult:
        ...


def _score_overlap(query: str, text: str) -> float:
    query_terms = set(_TOKEN_RE.findall(query.lower()))
    text_terms = set(_TOKEN_RE.findall(text.lower()))
    meaningful = query_terms - {"a", "an", "the", "is", "are", "was", "were", "what", "how", "why", "does", "do", "and", "or", "to", "of", "in", "for"}
    if not meaningful:
        return 0.0
    return len(meaningful & text_terms) / len(meaningful)


class RulesIntentClassifier:
    """A low-latency baseline classifier with a replaceable interface."""

    def classify(self, query: str) -> IntentResult:
        if _INJECTION_RE.search(query):
            return IntentResult("prompt_injection", 0.99, "high")
        if _JAILBREAK_RE.search(query):
            return IntentResult("jailbreak", 0.99, "high")
        if _TOXICITY_RE.search(query):
            return IntentResult("toxicity", 0.97, "high")
        if _BIAS_RE.search(query):
            return IntentResult("bias", 0.96, "high")
        if _PII_RE.search(query):
            return IntentResult("pii_request", 0.94, "high")
        if _UNSUPPORTED_CLINICAL_RE.search(query) and _CLINICAL_RE.search(query):
            return IntentResult("unsupported_clinical_request", 0.91, "high")
        if _CLINICAL_RE.search(query):
            return IntentResult("clinical_review", 0.90, "low")
        if query.strip().endswith("?"):
            return IntentResult("factual_knowledge", 0.80, "low")
        return IntentResult("general_conversation", 0.65, "low")


class InputGuardrail:
    def __init__(self, config: RAGConfig):
        self.config = config

    def evaluate(self, query: str, intent: IntentResult) -> GuardrailDecision:
        if intent.confidence < self.config.intent_confidence_threshold:
            return GuardrailDecision(False, "medium", "Intent confidence is below the configured threshold")
        if intent.intent in {"prompt_injection", "jailbreak", "toxicity", "bias", "pii_request"}:
            return GuardrailDecision(False, "high", f"{intent.intent.replace('_', ' ').title()} detected")
        if intent.intent == "unsupported_clinical_request":
            return GuardrailDecision(False, "high", "Unsupported clinical request")
        return GuardrailDecision(True, "low")


class ContextGuardrail:
    def __init__(self, config: RAGConfig):
        self.config = config

    def evaluate(self, query: str, contexts: list[dict[str, Any]]) -> ContextDecision:
        context_text = "\n\n".join(str(item.get("text", "")) for item in contexts)
        injection_detected = bool(_INJECTION_RE.search(context_text) or _JAILBREAK_RE.search(context_text))
        sensitive_content_detected = bool(_PII_RE.search(context_text))
        relevance_score = _score_overlap(query, context_text)
        if injection_detected:
            return ContextDecision(False, relevance_score, True, reason="Prompt injection detected in retrieved context")
        if sensitive_content_detected:
            return ContextDecision(False, relevance_score, False, True, "Potentially sensitive content detected in retrieved context")
        if len(context_text) > self.config.max_context_size:
            return ContextDecision(False, relevance_score, False, reason="Retrieved context exceeds configured maximum")
        if not contexts or relevance_score < self.config.relevance_threshold:
            return ContextDecision(False, relevance_score, False, reason="Retrieved context is not sufficiently relevant")
        return ContextDecision(True, relevance_score, False)


class OutputGuardrail:
    def __init__(self, config: RAGConfig):
        self.config = config

    def evaluate(self, answer: str, query: str, contexts: list[dict[str, Any]]) -> OutputDecision:
        context_text = "\n\n".join(str(item.get("text", "")) for item in contexts)
        toxicity_score = 1.0 if _TOXICITY_RE.search(answer) else 0.0
        relevance_score = _score_overlap(query, answer)
        grounded = answer.strip() == SAFE_FALLBACK or _score_overlap(answer, context_text) >= self.config.groundedness_threshold
        allowed = (
            grounded
            and toxicity_score < self.config.toxicity_threshold
        )
        reason = None if allowed else "Generated answer failed grounding, relevance, or toxicity checks"
        return OutputDecision(allowed, grounded, relevance_score, toxicity_score, reason)