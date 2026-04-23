from __future__ import annotations

from collections import defaultdict

from src.config import Settings
from src.models import ClaimState, Issue, NextAction, ResolvedField
from src.utils_text import similarity


class ReconcileClaimEvidenceTool:
    name = "reconcile_claim_evidence"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def run(self, state: ClaimState) -> ClaimState:
        self._detect_duplicates(state)
        self._rebuild_evidence_pool(state)
        issues: list[Issue] = []
        resolved = {}

        for field_name, items in state.evidence_pool.items():
            valid_items = [x for x in items if x.valid is not False]
            invalid_items = [x for x in items if x.valid is False]

            if invalid_items:
                issues.append(
                    Issue(
                        type="invalid",
                        description=f"Invalid {field_name} detected",
                        details="; ".join(f"{x.source}: {x.value}" for x in invalid_items),
                        documents=sorted({x.source for x in invalid_items}),
                    )
                )

            if not valid_items:
                resolved[field_name] = ResolvedField(
                    value=None,
                    confidence=None,
                    source=None,
                    reason=f"No valid {field_name} found.",
                    supporting_documents=[],
                )
                issues.append(
                    Issue(
                        type="missing",
                        description=f"Missing required field: {field_name}",
                        details=None,
                        documents=[],
                    )
                )
                continue

            grouped = defaultdict(list)
            for item in valid_items:
                grouped[item.normalized_value].append(item)

            if len(grouped) > 1:
                issues.append(
                    Issue(
                        type="inconsistency",
                        description=f"Conflicting values for {field_name}",
                        details="; ".join(f"{k}: {[x.source for x in v]}" for k, v in grouped.items()),
                        documents=sorted({x.source for x in valid_items}),
                    )
                )

            best_value, supporters = self._pick_best_value(field_name, grouped)
            confidence, reason = self._score_resolution(field_name, grouped, supporters)

            resolved[field_name] = ResolvedField(
                value=best_value,
                confidence=confidence,
                source=supporters[0].source if supporters else None,
                reason=reason,
                supporting_documents=sorted({x.source for x in supporters}),
            )

            if confidence != "high":
                issues.append(
                    Issue(
                        type="low_confidence",
                        description=f"Low-confidence resolution for {field_name}",
                        details=reason,
                        documents=sorted({x.source for x in supporters}),
                    )
                )

        for missing_doc in self._missing_required_document_types(state):
            issues.append(
                Issue(
                    type="missing",
                    description=f"Missing required document: {missing_doc}",
                    details=None,
                    documents=[],
                )
            )

        state.resolved_fields = resolved
        state.issues = issues
        state.status = self._decide_status(state)
        state.next_action = self._next_action_for_status(state)
        state.reasoning_summary = self._build_reasoning_summary(state)
        return state

    def _detect_duplicates(self, state: ClaimState) -> None:
        docs = [d for d in state.documents if d.read and d.text]
        for i, left in enumerate(docs):
            for right in docs[i + 1:]:
                if right.duplicate_of:
                    continue
                if left.fingerprint and right.fingerprint and left.fingerprint == right.fingerprint:
                    right.duplicate_of = left.file_name
                    continue
                if left.document_type == right.document_type and similarity(left.text[:2500], right.text[:2500]) > 0.97:
                    right.duplicate_of = left.file_name

    def _rebuild_evidence_pool(self, state: ClaimState) -> None:
        pool = {"vin": [], "date_of_loss": [], "insurance_payout": [], "loan_balance": []}
        for doc in state.documents:
            if doc.duplicate_of:
                continue
            for e in doc.evidence:
                pool[e.field_name].append(e)
        state.evidence_pool = pool

    def _pick_best_value(self, field_name: str, grouped: dict) -> tuple[str, list]:
        best_value = None
        best_items = []
        best_score = -1

        for value, items in grouped.items():
            score = 0
            score += len(items) * 5
            for item in items:
                score += self.settings.field_source_weights.get(field_name, {}).get(item.document_type, 1)
                score += {"high": 3, "medium": 2, "low": 1}[item.confidence]
            if score > best_score:
                best_score = score
                best_value = value
                best_items = items

        return best_value or "", best_items

    def _score_resolution(self, field_name: str, grouped: dict, supporters: list) -> tuple[str, str | None]:
        if len(grouped) == 1 and len({x.source for x in supporters}) >= 2:
            return "high", None
        if len(grouped) == 1 and any(x.confidence == "high" for x in supporters):
            return "high", None
        if len(grouped) > 1:
            return "medium", f"Best current value selected from conflicting evidence for {field_name}."
        return "medium", f"Resolved from limited evidence for {field_name}."

    def _missing_required_document_types(self, state: ClaimState) -> list[str]:
        identified = {d.document_type for d in state.documents if d.document_type in state.required_document_types}

        probable = set()
        for d in state.documents:
            if d.document_type in state.required_document_types:
                continue

            lower_name = d.file_name.lower()
            confidence = d.document_confidence

            if confidence not in {"medium", "high"}:
                continue

            if any(x in lower_name for x in ["police", "incident", "report"]):
                probable.add("police_report")
            if any(x in lower_name for x in ["finance", "agreement", "loan"]):
                probable.add("finance_agreement")
            if any(x in lower_name for x in ["settlement", "breakdown", "payout"]):
                probable.add("settlement_breakdown")

    
        return [x for x in state.required_document_types if x not in identified and x not in probable]

    def _decide_status(self, state: ClaimState) -> str:
        if self._missing_required_document_types(state):
            return "incomplete"
        if any(issue.type in {"inconsistency", "invalid", "review", "low_confidence"} for issue in state.issues):
            return "needs_review"
        if any(v.value is None for v in state.resolved_fields.values()):
            return "incomplete"
        if any(v.confidence == "low" for v in state.resolved_fields.values()):
            return "needs_review"
        return "complete"

    def _next_action_for_status(self, state: ClaimState) -> NextAction:
        if state.status == "complete":
            return NextAction(type="finalize", message="Claim appears complete and ready to finalize.")
        if state.status == "incomplete":
            return NextAction(type="message_customer", message="Customer information or missing documents are still needed.")
        return NextAction(type="escalate", message="Claim needs manual review due to conflicts or unresolved uncertainty.")

    def _build_reasoning_summary(self, state: ClaimState) -> str:
        if state.status == "complete":
            return "All required document types are present and the extracted fields are sufficiently supported."
        if state.status == "incomplete":
            return "The claim is still missing required documents or required field coverage."
        return "The claim has conflicting or uncertain evidence that should be reviewed manually."