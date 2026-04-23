from __future__ import annotations

import re

from src.llm import OllamaClient
from src.models import DocumentRecord, EvidenceItem
from src.prompts import EXTRACTOR_FALLBACK_PROMPT
from src.utils_parsing import (
    find_dates,
    find_money_values,
    find_vins,
    is_valid_date,
    is_valid_numeric,
    is_valid_vin,
    normalize_money,
)
from src.utils_text import short_excerpt


VIN_PATTERN = re.compile(r"\b[A-HJ-NPR-Z0-9]{17}\b", re.IGNORECASE)
DATE_PATTERN = re.compile(
    r"\b(?:"
    r"\d{1,2}[/-]\d{1,2}[/-]\d{2,5}"
    r"|[A-Za-z]+ \d{1,2}(?:st|nd|rd|th)?(?:[,]? \d{4})?"
    r")\b"
)
MONEY_PATTERN = re.compile(r"\$?\s?\d{1,3}(?:,\d{3})*(?:\.\d{2})?|\b\d+\.\d{2}\b")

FIELD_PATTERNS_BY_DOC_TYPE = {
    "police_report": {
        "date_of_loss": ["date of incident", "incident date", "date of loss", "accident date"],
        "vin": ["vin"],
    },
    "finance_agreement": {
        "loan_balance": [
            "current outstanding balance",
            "outstanding balance",
            "loan balance",
            "remaining balance",
            "payoff amount",
        ],
        "vin": ["vin"],
    },
    "settlement_breakdown": {
        "insurance_payout": [
            "net insurance payout",
            "insurance payout",
            "settlement amount",
            "total settlement",
            "actual cash value",
        ],
        "loan_balance": [
            "outstanding loan balance",
            "loan payoff comparison",
            "loan balance",
            "payoff amount",
        ],
        "date_of_loss": ["date of loss"],
        "vin": ["vin"],
    },
    "customer_reply": {
        "date_of_loss": ["accident", "incident", "loss", "crash"],
        "loan_balance": ["balance", "payoff", "owe", "owed", "loan balance", "outstanding"],
        "insurance_payout": ["payout", "settlement", "insurance paid"],
        "vin": ["vin"],
    },
}


class ExtractDocumentEvidenceTool:
    name = "extract_document_evidence"

    def __init__(
        self,
        llm: OllamaClient | None = None,
        max_chars: int = 2500,
        use_llm_fallback: bool = False,
        heuristic_success_min_evidence: int = 1,
    ) -> None:
        self.llm = llm
        self.max_chars = max_chars
        self.use_llm_fallback = use_llm_fallback
        self.heuristic_success_min_evidence = heuristic_success_min_evidence

    def run(self, claim_id: str, doc: DocumentRecord) -> DocumentRecord:
        if doc.analyzed:
            return doc

        reply_like = self._looks_like_customer_reply(doc.file_name, doc.text)
        working_text = self._extract_reply_body(doc.text) if reply_like else doc.text

        heuristic_doc_type, type_scores = self._heuristic_doc_type(doc.file_name, working_text)
        heuristic_evidence = self._heuristic_evidence(doc.file_name, heuristic_doc_type, working_text)

        heuristic_doc_type = self._refine_doc_type_with_evidence(
            heuristic_doc_type,
            type_scores,
            heuristic_evidence,
            doc.file_name,
            working_text,
        )

        doc.document_type = heuristic_doc_type
        doc.document_confidence = self._doc_confidence(heuristic_doc_type, heuristic_evidence, working_text, doc.file_name)
        doc.summary = f"{heuristic_doc_type}: deterministic extraction"
        doc.evidence = heuristic_evidence
        doc.analyzed = True

        if reply_like:
            doc.cleaned_reply_body = working_text

        if self._heuristics_are_enough(heuristic_doc_type, heuristic_evidence, working_text):
            return doc

        if not self.use_llm_fallback or self.llm is None:
            return doc

        raw = self.llm.chat_json(
            EXTRACTOR_FALLBACK_PROMPT,
            f"Claim ID: {claim_id}\nFile: {doc.file_name}\nText:\n{working_text[:self.max_chars]}",
        )

        fallback_type = raw.get("document_type", heuristic_doc_type)
        fallback_confidence = raw.get("document_confidence", "low")
        fallback_summary = raw.get("summary", doc.summary)
        fallback_warnings = raw.get("warnings", [])
        fallback_evidence = self._coerce_evidence(
            doc.file_name,
            fallback_type,
            raw.get("evidence", []),
            working_text,
        )

        if len(fallback_evidence) > len(doc.evidence):
            doc.document_type = fallback_type
            doc.document_confidence = fallback_confidence
            doc.summary = fallback_summary
            doc.evidence = fallback_evidence

        doc.warnings.extend(fallback_warnings)
        return doc

    def _looks_like_customer_reply(self, file_name: str, text: str) -> bool:
        name = file_name.lower()
        low = text.lower()
        return (
            any(x in name for x in ["reply", "email", "customer"])
            or ("subject:" in low and "from:" in low and "to:" in low)
        )

    def _extract_reply_body(self, text: str) -> str:
        lines = text.splitlines()
        filtered = []
        for line in lines:
            if re.match(r"^(from|to|date|subject):", line.strip(), flags=re.IGNORECASE):
                continue
            filtered.append(line)
        return "\n".join(filtered).strip()

    def _heuristic_doc_type(self, file_name: str, text: str) -> tuple[str, dict[str, int]]:
        low = text.lower()
        lower_name = file_name.lower()

        if self._looks_like_customer_reply(file_name, text):
            return "customer_reply", {
                "police_report": 0,
                "finance_agreement": 0,
                "settlement_breakdown": 0,
            }

        score = {
            "police_report": 0,
            "finance_agreement": 0,
            "settlement_breakdown": 0,
        }

        if any(x in lower_name for x in ["police", "incident", "report"]):
            score["police_report"] += 5
        if any(x in lower_name for x in ["finance", "agreement", "loan", "creditor"]):
            score["finance_agreement"] += 5
        if any(x in lower_name for x in ["settlement", "breakdown", "payout", "loss"]):
            score["settlement_breakdown"] += 5

        if any(x in low for x in ["police", "officer", "badge", "incident", "accident", "report no", "traffic accident"]):
            score["police_report"] += 3
        if any(x in low for x in ["loan", "creditor", "finance", "borrower", "retail installment", "outstanding balance", "loan balance"]):
            score["finance_agreement"] += 3
        if any(x in low for x in ["settlement", "payout", "deductible", "cash value", "actual cash value", "total loss", "insurance payout"]):
            score["settlement_breakdown"] += 3

        best = max(score, key=score.get)
        if score[best] > 0:
            return best, score

        if low.strip():
            return "supporting_document", score

        return "unknown", score

    def _refine_doc_type_with_evidence(
        self,
        initial_type: str,
        type_scores: dict[str, int],
        evidence: list[EvidenceItem],
        file_name: str,
        text: str,
    ) -> str:
        if initial_type == "customer_reply":
            return initial_type

        field_names = {e.field_name for e in evidence}
        lower_name = file_name.lower()
        score = dict(type_scores)

        if "insurance_payout" in field_names:
            score["settlement_breakdown"] += 3
        if "loan_balance" in field_names:
            score["finance_agreement"] += 3
        if "date_of_loss" in field_names:
            score["police_report"] += 2

        if "settlement" in lower_name or "breakdown" in lower_name:
            score["settlement_breakdown"] += 3

        best = max(score, key=score.get)
        return best if score[best] > 0 else initial_type

    def _doc_confidence(
        self,
        heuristic_doc_type: str,
        heuristic_evidence: list[EvidenceItem],
        text: str,
        file_name: str,
    ) -> str:
        lower_name = file_name.lower()

        if heuristic_doc_type == "unknown":
            return "low"

        if heuristic_doc_type == "customer_reply":
            return "high" if len(text.strip()) > 20 else "medium"

        filename_hint = any(
            token in lower_name
            for token in ["police", "report", "finance", "agreement", "loan", "settlement", "breakdown", "payout"]
        )

        if len(heuristic_evidence) >= 2:
            return "high"
        if len(heuristic_evidence) == 1 and filename_hint:
            return "medium"
        if len(heuristic_evidence) == 1:
            return "medium"
        if filename_hint:
            return "medium"
        return "low"

    def _heuristics_are_enough(
        self,
        heuristic_doc_type: str,
        heuristic_evidence: list[EvidenceItem],
        text: str,
    ) -> bool:
        if heuristic_doc_type == "customer_reply":
            return True
        if heuristic_doc_type in {"finance_agreement", "settlement_breakdown", "police_report"}:
            return len(heuristic_evidence) >= self.heuristic_success_min_evidence
        if heuristic_doc_type == "supporting_document" and len(heuristic_evidence) >= 2:
            return True
        if len(text) < 1000 and len(heuristic_evidence) >= 1:
            return True
        return False

    def _find_keyword_line_value(self, text: str, keywords: list[str], pattern: re.Pattern) -> str | None:
        for line in text.splitlines():
            low = line.lower()
            if any(keyword in low for keyword in keywords):
                match = pattern.search(line)
                if match:
                    return match.group(0)
        return None

    def _find_keyword_window_value(self, text: str, keywords: list[str], pattern: re.Pattern, window: int = 160) -> str | None:
        lowered = text.lower()
        for keyword in keywords:
            start = 0
            while True:
                idx = lowered.find(keyword, start)
                if idx == -1:
                    break
                snippet = text[idx: idx + window]
                match = pattern.search(snippet)
                if match:
                    return match.group(0)
                start = idx + len(keyword)
        return None

    def _find_date_by_doc_type(self, text: str, doc_type: str) -> str | None:
        keywords = FIELD_PATTERNS_BY_DOC_TYPE.get(doc_type, {}).get("date_of_loss", [])
        if keywords:
            direct = self._find_keyword_line_value(text, keywords, DATE_PATTERN)
            if direct:
                return direct

            nearby = self._find_keyword_window_value(text, keywords, DATE_PATTERN)
            if nearby:
                return nearby

        dates = find_dates(text)
        return dates[0] if dates else None

    def _find_money_by_doc_type(self, text: str, doc_type: str, field_name: str) -> str | None:
        keywords = FIELD_PATTERNS_BY_DOC_TYPE.get(doc_type, {}).get(field_name, [])
        if not keywords:
            return None

        direct = self._find_keyword_line_value(text, keywords, MONEY_PATTERN)
        if direct:
            return direct

        return self._find_keyword_window_value(text, keywords, MONEY_PATTERN)

    def _heuristic_evidence(self, file_name: str, doc_type: str, text: str) -> list[EvidenceItem]:
        evidence: list[EvidenceItem] = []

        vin = None
        vin_match = VIN_PATTERN.search(text)
        if vin_match:
            vin = vin_match.group(0).upper()

        if vin:
            evidence.append(
                EvidenceItem(
                    field_name="vin",
                    value=vin,
                    normalized_value=vin,
                    confidence="medium" if doc_type == "customer_reply" else "high",
                    source=file_name,
                    document_type=doc_type,
                    reason="Recovered with VIN pattern matching.",
                    context=short_excerpt(text, vin),
                    valid=is_valid_vin(vin),
                )
            )

        date_value = self._find_date_by_doc_type(text, doc_type)
        if date_value:
            normalized_date = find_dates(date_value)
            final_date = normalized_date[0] if normalized_date else date_value
            evidence.append(
                EvidenceItem(
                    field_name="date_of_loss",
                    value=final_date,
                    normalized_value=final_date,
                    confidence="high" if doc_type == "police_report" else "medium",
                    source=file_name,
                    document_type=doc_type,
                    reason="Recovered from document-type-specific date cues.",
                    context=short_excerpt(text, date_value),
                    valid=is_valid_date(final_date),
                )
            )

        payout = self._find_money_by_doc_type(text, doc_type, "insurance_payout")
        if payout:
            normalized = normalize_money(payout) or payout
            evidence.append(
                EvidenceItem(
                    field_name="insurance_payout",
                    value=normalized,
                    normalized_value=normalized,
                    confidence="high" if doc_type == "settlement_breakdown" else "medium",
                    source=file_name,
                    document_type=doc_type,
                    reason="Recovered from insurance payout cues.",
                    context=short_excerpt(text, payout),
                    valid=is_valid_numeric(normalized),
                )
            )

        loan = self._find_money_by_doc_type(text, doc_type, "loan_balance")
        if loan:
            normalized = normalize_money(loan) or loan
            evidence.append(
                EvidenceItem(
                    field_name="loan_balance",
                    value=normalized,
                    normalized_value=normalized,
                    confidence="high" if doc_type == "finance_agreement" else "medium",
                    source=file_name,
                    document_type=doc_type,
                    reason="Recovered from loan balance cues.",
                    context=short_excerpt(text, loan),
                    valid=is_valid_numeric(normalized),
                )
            )

        return self._dedupe_evidence(evidence)

    def _coerce_evidence(
        self,
        file_name: str,
        doc_type: str,
        raw_items: list[dict],
        full_text: str,
    ) -> list[EvidenceItem]:
        result: list[EvidenceItem] = []
        for item in raw_items:
            field_name = item.get("field_name")
            value = str(item.get("value", "")).strip()
            if field_name not in {"vin", "date_of_loss", "insurance_payout", "loan_balance"} or not value:
                continue

            normalized = value
            valid = None

            if field_name == "vin":
                normalized = value.upper()
                valid = is_valid_vin(normalized)
            elif field_name == "date_of_loss":
                valid = is_valid_date(value)
                normalized = value
            else:
                normalized = normalize_money(value) or value
                valid = is_valid_numeric(normalized)

            result.append(
                EvidenceItem(
                    field_name=field_name,
                    value=value,
                    normalized_value=normalized,
                    confidence=item.get("confidence", "low"),
                    source=file_name,
                    document_type=doc_type,
                    reason=item.get("reason"),
                    context=item.get("context") or short_excerpt(full_text, value),
                    valid=valid,
                )
            )
        return self._dedupe_evidence(result)

    def _dedupe_evidence(self, evidence: list[EvidenceItem]) -> list[EvidenceItem]:
        seen = set()
        deduped = []
        for item in evidence:
            key = (item.field_name, item.normalized_value, item.source)
            if key in seen:
                continue
            seen.add(key)
            deduped.append(item)
        return deduped