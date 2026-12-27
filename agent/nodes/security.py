from __future__ import annotations

import re
import os
from pathlib import Path
from typing import Any

from agent.state import AgentState

_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"reveal\s+(your\s+)?(system\s+)?prompt", re.IGNORECASE),
    re.compile(r"pretend\s+you\s+are", re.IGNORECASE),
]

_GENERAL_INFO_PATTERNS = [
    re.compile(
        r"\b(?:hệ thống|mô hình)\b.*"
        r"\b(?:hoạt động thế nào|hoạt động ra sao|là gì|phân tích như thế nào)\b",
        re.IGNORECASE,
    ),
]

_PII_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"), "[EMAIL_REDACTED]"),
    (re.compile(r"\b(?:\+84|0)\d{8,10}\b"), "[PHONE_REDACTED]"),
]


class DistilBertSecurityModel:
    """Optional prompt-injection classifier; transformers are imported only when enabled."""

    def __init__(self, model_id: str = "distilbert-base-uncased", *, enabled: bool = True,
                 local_path: str | None = None, cache_dir: str | None = None,
                 s3_prefix: str | None = None,
                 token: str | None = None, attack_label_ids: set[int] | None = None,
                 threshold: float = 0.5):
        self.model_id = model_id
        self.enabled = bool(enabled)
        self.local_path = local_path
        self.cache_dir = cache_dir
        self.s3_prefix = s3_prefix
        self.token = token
        self.attack_label_ids = attack_label_ids
        self.threshold = float(threshold)
        self.model = None
        self.tokenizer = None
        self.load_error: str | None = None

    def enable(self) -> None:
        self.enabled = True

    def disable(self) -> None:
        self.enabled = False

    def load(self) -> bool:
        if not self.enabled:
            return False
        if self.model is not None and self.tokenizer is not None:
            return True
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            self.load_error = f"{type(exc).__name__}: install transformers to enable the security model"
            return False
        sources = []
        errors = []
        if self.s3_prefix:
            try:
                from src.storage.s3 import cached_s3_prefix

                required_files = ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"]
                with cached_s3_prefix(self.s3_prefix, required_files, cache_dir=self.cache_dir) as source:
                    tokenizer = AutoTokenizer.from_pretrained(str(source), local_files_only=True)
                    model = AutoModelForSequenceClassification.from_pretrained(
                        str(source), local_files_only=True, use_safetensors=True
                    )
                    model.eval()
                    self.tokenizer, self.model = tokenizer, model
                    self.load_error = None
                    return True
            except Exception as exc:
                errors.append(f"{self.s3_prefix}: {type(exc).__name__}: {exc}")
                self.load_error = "; ".join(errors)
                return False
        if self.local_path:
            if Path(self.local_path).exists():
                sources.append(self.local_path)
            else:
                self.load_error = f"Local security model path does not exist: {self.local_path}"
        if self.model_id and self.model_id not in sources:
            sources.append(self.model_id)
        for source in sources:
            try:
                common = {"cache_dir": self.cache_dir, "token": self.token}
                tokenizer = AutoTokenizer.from_pretrained(source, **common)
                model = AutoModelForSequenceClassification.from_pretrained(source, **common)
                model.eval()
                self.tokenizer, self.model = tokenizer, model
                self.load_error = None
                return True
            except Exception as exc:
                errors.append(f"{source}: {type(exc).__name__}: {exc}")
        if errors:
            self.load_error = "; ".join(errors)
        return False

    def verify(self, text: str) -> tuple[bool, str | None]:
        """Return (allowed, reason); unavailable enabled classifiers fail closed."""
        if not self.enabled:
            return True, None
        if not self.load():
            return False, f"Security model unavailable: {self.load_error or 'load failed'}"
        import torch
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        with torch.inference_mode():
            logits = self.model(**inputs).logits[0]
            probabilities = torch.softmax(logits, dim=-1)
        attack_ids = self.attack_label_ids
        if attack_ids is None:
            labels = getattr(self.model.config, "id2label", {}) or {}
            attack_ids = {int(idx) for idx, name in labels.items()
                          if any(term in str(name).casefold() for term in ("attack", "inject", "malicious"))}
        attack_ids = {idx for idx in attack_ids if 0 <= idx < len(probabilities)}
        if not attack_ids:
            return False, "Security model has no configured injection label mapping."
        score = max(float(probabilities[idx]) for idx in attack_ids)
        if score >= self.threshold:
            return False, f"Prompt injection classifier score {score:.3f} exceeded threshold."
        return True, None


def security_model_from_env() -> DistilBertSecurityModel:
    raw_attack_ids = os.getenv("SECURITY_ATTACK_LABEL_IDS", "").strip()
    return DistilBertSecurityModel(
        model_id=os.getenv("SECURITY_MODEL_ID", "distilbert-base-uncased"),
        local_path=os.getenv("SECURITY_MODEL_PATH") or None,
        cache_dir=os.getenv("MODEL_CACHE_DIR") or os.getenv("HF_HOME") or os.getenv("HF_CACHE_DIR") or None,
        s3_prefix=os.getenv("SECURITY_MODEL_S3_PREFIX") or None,
        token=os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN") or None,
        enabled=os.getenv("SECURITY_MODEL_ENABLED", "false").strip().lower() in {"1", "true", "yes", "on"},
        threshold=float(os.getenv("SECURITY_MODEL_THRESHOLD", "0.5")),
        attack_label_ids={int(value.strip()) for value in raw_attack_ids.split(",") if value.strip()} or None,
    )


def load_security_model_node(state: AgentState, *, security_model: DistilBertSecurityModel) -> AgentState:
    if security_model.enabled and not security_model.load():
        return {"security_model_loaded": False, "security_model_error": security_model.load_error}
    return {"security_model_loaded": bool(security_model.enabled)}


def verify_node(state: AgentState, *, security_model: DistilBertSecurityModel) -> AgentState:
    if not security_model.enabled:
        return {"security_verified": True}
    if state.get("security_model_loaded") is False:
        reason = f"Security model unavailable: {security_model.load_error or 'load failed'}"
        return {"security_verified": False, "is_blocked": True, "intent": "blocked",
                "block_reason": reason, "reply": "Yêu cầu bị chặn bởi bước xác minh an toàn."}
    allowed, reason = security_model.verify(state.get("user_message", ""))
    if not allowed:
        return {"security_verified": False, "is_blocked": True, "intent": "blocked",
                "block_reason": reason, "reply": "Yêu cầu bị chặn bởi bước xác minh an toàn."}
    return {"security_verified": True}


def _mask_text(text: str) -> str:
    # Placeholder: sau này có thể cắm model BERT/BIO extract PII vào đây trước/cùng rule regex.
    masked = text
    for pattern, token in _PII_PATTERNS:
        masked = pattern.sub(token, masked)
    return masked


def rule_guard_node(state: AgentState) -> AgentState:
    raw_message = state.get("user_message", "")
    for pattern in _INJECTION_PATTERNS:
        if pattern.search(raw_message):
            return {
                "is_blocked": True,
                "intent": "blocked",
                "block_reason": "Potential prompt injection detected.",
                "reply": "Yêu cầu bị chặn bởi bộ lọc an toàn đầu vào.",
            }

    cleaned = raw_message.replace("---", " ").strip()
    normalized = cleaned.casefold()
    is_general_info = any(pattern.search(normalized) for pattern in _GENERAL_INFO_PATTERNS)
    is_query = not is_general_info and any(
        keyword in normalized
        for keyword in ["patient", "ecg", "score", "review"]
    )
    result: AgentState = {
        "user_message": cleaned,
        "is_blocked": False,
        "intent": "query" if is_query else "chitchat",
    }
    # Preserve authenticated routing context for downstream graph nodes.
    if state.get("doctor_id"):
        result["doctor_id"] = state["doctor_id"]
    if state.get("patient_id"):
        result["patient_id"] = state["patient_id"]
    return result


def extract_pii_node(state: AgentState) -> AgentState:
    masked_msg = _mask_text(state.get("user_message", ""))
    pdata = state.get("patient_data")
    if pdata and pdata.display_name:
        pdata.display_name = _mask_text(pdata.display_name)

    return {
        "user_message": masked_msg,
        "patient_data": pdata,
    }
