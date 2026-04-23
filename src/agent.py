from __future__ import annotations

import json
from pathlib import Path

from pydantic import ValidationError

from src.config import Settings
from src.llm import OllamaClient
from src.models import (
    BatchResult,
    ClaimResult,
    ClaimState,
    DocumentRecord,
    PlannerDecision,
    ToolTrace,
)
from src.prompts import PLANNER_PROMPT
from src.tools_draft_customer_message import DraftCustomerMessageTool
from src.tools_extract_document_evidence import ExtractDocumentEvidenceTool
from src.tools_prioritize_claims import PrioritizeClaimsTool
from src.tools_read_document import ReadDocumentTool
from src.tools_reconcile_claim_evidence import ReconcileClaimEvidenceTool
from src.utils_text import fingerprint_text, similarity


class ClaimsRuntimeAgent:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

        self.planner_llm = OllamaClient(
            settings.planner_model,
            settings.ollama_url,
            settings.ollama_timeout_seconds,
        )

        extractor_llm = None
        if settings.use_llm_extractor_fallback:
            extractor_llm = OllamaClient(
                settings.extractor_fallback_model,
                settings.ollama_url,
                settings.ollama_timeout_seconds,
            )

        self.read_tool = ReadDocumentTool(settings)
        self.extract_tool = ExtractDocumentEvidenceTool(
            llm=extractor_llm,
            max_chars=settings.max_doc_chars,
            use_llm_fallback=settings.use_llm_extractor_fallback,
            heuristic_success_min_evidence=settings.heuristic_success_min_evidence,
        )
        self.reconcile_tool = ReconcileClaimEvidenceTool(settings)
        self.message_tool = DraftCustomerMessageTool()
        self.prioritize_tool = PrioritizeClaimsTool()

    def process_claim(
        self,
        claim_path: str,
        runtime_reply_text: str | None = None,
        runtime_reply_name: str = "runtime_customer_reply.txt",
        use_cache: bool = True,
    ) -> ClaimResult:
        cache_file = self._claim_cache_file(claim_path)

        if (
            use_cache
            and not self.settings.refresh_cache
            and runtime_reply_text is None
            and cache_file.exists()
        ):
            return ClaimResult.model_validate_json(cache_file.read_text(encoding="utf-8"))

        state = self._load_claim_state(claim_path, runtime_reply_text, runtime_reply_name)

        for step in range(1, self.settings.max_steps + 1):
            state.step_count = step

            decision = self._plan_next_action(state)
            state.planner_history.append(decision)
            self._execute_decision(state, decision, step)

            if decision.action in {"finalize", "escalate", "stop"}:
                break

            if self._all_docs_processed(state) and not self._already_reconciled_last(state):
                self.reconcile_tool.run(state)
                state.tool_traces.append(
                    ToolTrace(
                        step=step,
                        tool=self.reconcile_tool.name,
                        why="All available documents were processed, so the claim evidence was reconciled.",
                        input_summary={"documents": len(state.documents)},
                        output_summary={"status": state.status, "issues": len(state.issues)},
                    )
                )

                final_decision = self._choose_final_action(state)
                state.planner_history.append(final_decision)
                self._execute_decision(state, final_decision, step + 1)
                break

        result = self._to_result(state)

        if runtime_reply_text is None:
            out_dir = self._claim_output_dir(claim_path)
            out_dir.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(result.model_dump_json(indent=2), encoding="utf-8")

        return result

    def process_all_claims(self, claims_root: str, use_cache: bool = True) -> BatchResult:
        root = Path(claims_root)
        claim_dirs = sorted([p for p in root.iterdir() if p.is_dir() and p.name != "outputs"])
        claims = [self.process_claim(str(p), use_cache=use_cache) for p in claim_dirs]
        order = self.prioritize_tool.run(claims)

        batch_result = BatchResult(claims=claims, processing_order=order)

        out_dir = self._root_outputs_dir(claims_root)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "batch_result.json").write_text(
            batch_result.model_dump_json(indent=2),
            encoding="utf-8",
        )

        return batch_result

    def _root_outputs_dir(self, claims_root: str) -> Path:
        out_dir = Path(claims_root) / "outputs"
        out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir

    def _claim_output_dir(self, claim_path: str) -> Path:
        claim_id = Path(claim_path).name
        out_dir = self._root_outputs_dir(self.settings.claims_root) / claim_id
        out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir

    def _claim_cache_file(self, claim_path: str) -> Path:
        return self._claim_output_dir(claim_path) / "claim_result.json"

    def _load_claim_state(
        self,
        claim_path: str,
        runtime_reply_text: str | None,
        runtime_reply_name: str,
    ) -> ClaimState:
        claim_dir = Path(claim_path)
        docs: list[DocumentRecord] = []

        for fp in sorted(claim_dir.iterdir()):
            if not fp.is_file():
                continue

            lower_name = fp.name.lower()
            is_reply_like = any(x in lower_name for x in ["reply", "email", "customer"])

            if runtime_reply_text is not None and is_reply_like:
                continue

            docs.append(
                DocumentRecord(
                    document_id=fp.name,
                    file_name=fp.name,
                    path=str(fp),
                    extension=fp.suffix.lower(),
                    document_type="customer_reply" if is_reply_like else "unknown",
                )
            )

        if runtime_reply_text:
            docs.append(
                DocumentRecord(
                    document_id=runtime_reply_name,
                    file_name=runtime_reply_name,
                    path=runtime_reply_name,
                    extension=".txt",
                    read=True,
                    analyzed=False,
                    text=runtime_reply_text,
                    read_method="runtime_text",
                    text_quality="high" if len(runtime_reply_text) > 120 else "medium",
                    fingerprint=fingerprint_text(runtime_reply_text),
                    document_type="customer_reply",
                )
            )

        return ClaimState(
            claim_id=claim_dir.name,
            claim_path=str(claim_dir),
            required_document_types=self.settings.required_document_types,
            documents=docs,
        )

    def _plan_next_action(self, state: ClaimState) -> PlannerDecision:
        unread = [d for d in state.documents if not d.read and not d.duplicate_of]
        unanalyzed = [d for d in state.documents if d.read and not d.analyzed and not d.duplicate_of]

        if len(unread) == 1:
            return PlannerDecision(
                thought="Only one unread document remains, so read it next.",
                action="read_document",
                arguments={"document_id": unread[0].document_id},
            )

        if len(unread) > 1:
            return self._planner_or_fallback(state, unread=unread, unanalyzed=unanalyzed)

        if len(unanalyzed) == 1:
            return PlannerDecision(
                thought="Only one read-but-unanalyzed document remains, so extract evidence from it next.",
                action="extract_document_evidence",
                arguments={"document_id": unanalyzed[0].document_id},
            )

        if len(unanalyzed) > 1:
            return self._planner_or_fallback(state, unread=unread, unanalyzed=unanalyzed)

        return PlannerDecision(
            thought="All available documents have been processed.",
            action="stop",
            arguments={},
        )

    def _planner_or_fallback(
        self,
        state: ClaimState,
        unread: list[DocumentRecord],
        unanalyzed: list[DocumentRecord],
    ) -> PlannerDecision:
        prompt = self._build_planner_user_prompt(state)

        try:
            raw = self.planner_llm.chat_json(PLANNER_PROMPT, prompt)
            decision = PlannerDecision(**raw)
        except (RuntimeError, ValidationError):
            if unread:
                decision = PlannerDecision(
                    thought="Planner unavailable, so fall back to the strongest unread document.",
                    action="read_document",
                    arguments={"document_id": self._default_unread_doc(unread).document_id},
                )
            elif unanalyzed:
                decision = PlannerDecision(
                    thought="Planner unavailable, so fall back to the strongest unanalyzed document.",
                    action="extract_document_evidence",
                    arguments={"document_id": self._default_unanalyzed_doc(unanalyzed).document_id},
                )
            else:
                decision = PlannerDecision(
                    thought="Planner unavailable, so stop safely.",
                    action="stop",
                    arguments={},
                )

        return self._guard_decision(state, decision)

    def _choose_final_action(self, state: ClaimState) -> PlannerDecision:
        if state.status == "complete":
            return PlannerDecision(
                thought="The claim is complete after reconciliation, so finalize it.",
                action="finalize",
                arguments={},
            )

        if state.status == "incomplete":
            return PlannerDecision(
                thought="The claim is incomplete after reconciliation, so draft a customer message.",
                action="draft_customer_message",
                arguments={},
            )

        return PlannerDecision(
            thought="The claim needs review after reconciliation, so escalate it.",
            action="escalate",
            arguments={},
        )

    def _guard_decision(self, state: ClaimState, decision: PlannerDecision) -> PlannerDecision:
        unread = [d for d in state.documents if not d.read and not d.duplicate_of]
        unanalyzed = [d for d in state.documents if d.read and not d.analyzed and not d.duplicate_of]

        if unread:
            if decision.action != "read_document":
                return PlannerDecision(
                    thought="Unread documents still exist, so the next valid action must be read_document.",
                    action="read_document",
                    arguments={"document_id": self._default_unread_doc(unread).document_id},
                )

            doc_id = decision.arguments.get("document_id")
            unread_ids = {d.document_id for d in unread}
            if doc_id not in unread_ids:
                return PlannerDecision(
                    thought="Planner selected an invalid unread target, so falling back to the strongest unread document.",
                    action="read_document",
                    arguments={"document_id": self._default_unread_doc(unread).document_id},
                )
            return decision

        if unanalyzed:
            if decision.action != "extract_document_evidence":
                return PlannerDecision(
                    thought="Read but unanalyzed documents still exist, so the next valid action must be extract_document_evidence.",
                    action="extract_document_evidence",
                    arguments={"document_id": self._default_unanalyzed_doc(unanalyzed).document_id},
                )

            doc_id = decision.arguments.get("document_id")
            unanalyzed_ids = {d.document_id for d in unanalyzed}
            if doc_id not in unanalyzed_ids:
                return PlannerDecision(
                    thought="Planner selected an invalid extraction target, so falling back to the strongest unanalyzed document.",
                    action="extract_document_evidence",
                    arguments={"document_id": self._default_unanalyzed_doc(unanalyzed).document_id},
                )
            return decision

        return decision

    def _execute_decision(self, state: ClaimState, decision: PlannerDecision, step: int) -> None:
        if decision.action == "read_document":
            doc = self._get_doc(state, decision.arguments["document_id"])
            updated = self.read_tool.run(doc)
            self._replace_doc(state, updated)
            self._mark_early_duplicate_if_any(state, updated.document_id)

            state.tool_traces.append(
                ToolTrace(
                    step=step,
                    tool=self.read_tool.name,
                    why=decision.thought,
                    input_summary={"document_id": doc.document_id},
                    output_summary={
                        "read_method": updated.read_method,
                        "text_quality": updated.text_quality,
                        "chars": len(updated.text),
                        "duplicate_of": updated.duplicate_of,
                        "warnings": updated.warnings[-5:],
                    },
                )
            )
            return

        if decision.action == "extract_document_evidence":
            doc = self._get_doc(state, decision.arguments["document_id"])
            updated = self.extract_tool.run(state.claim_id, doc)
            self._replace_doc(state, updated)

            state.tool_traces.append(
                ToolTrace(
                    step=step,
                    tool=self.extract_tool.name,
                    why=decision.thought,
                    input_summary={"document_id": doc.document_id},
                    output_summary={
                        "document_type": updated.document_type,
                        "document_confidence": updated.document_confidence,
                        "evidence_count": len(updated.evidence),
                    },
                )
            )
            return

        if decision.action == "draft_customer_message":
            message = self.message_tool.run(state)
            state.customer_message = message
            state.next_action.type = "message_customer"
            state.next_action.message = "Message customer with next steps."
            state.tool_traces.append(
                ToolTrace(
                    step=step,
                    tool=self.message_tool.name,
                    why=decision.thought,
                    input_summary={"status": state.status},
                    output_summary={"message_chars": len(message)},
                )
            )
            return

        if decision.action == "finalize":
            state.next_action.type = "finalize"
            state.next_action.message = "Claim is ready to finalize."
            return

        if decision.action == "escalate":
            state.next_action.type = "escalate"
            state.next_action.message = "Escalate for manual review."
            return

        state.next_action.type = "stop"
        state.next_action.message = "Stopped without further action."

    def _build_planner_user_prompt(self, state: ClaimState) -> str:
        unread_docs = [
            {
                "document_id": d.document_id,
                "file_name": d.file_name,
                "extension": d.extension,
            }
            for d in state.documents if not d.read and not d.duplicate_of
        ]

        unanalyzed_docs = [
            {
                "document_id": d.document_id,
                "file_name": d.file_name,
                "document_type": d.document_type,
                "document_confidence": d.document_confidence,
                "text_quality": d.text_quality,
            }
            for d in state.documents if d.read and not d.analyzed and not d.duplicate_of
        ]

        state_summary = {
            "claim_id": state.claim_id,
            "current_status": state.status,
            "unread_docs": unread_docs,
            "unanalyzed_docs": unanalyzed_docs,
            "missing_document_types": state.missing_document_types(),
            "issues": [i.description for i in state.issues[:4]],
            "available_actions": [
                "read_document",
                "extract_document_evidence",
                "finalize",
                "escalate",
                "draft_customer_message",
                "stop",
            ],
        }

        return json.dumps(state_summary, indent=2)

    def _default_unread_doc(self, unread: list[DocumentRecord]) -> DocumentRecord:
        def score(doc: DocumentRecord) -> tuple[int, int, int, str]:
            name = doc.file_name.lower()

            probable_required = 0
            if any(x in name for x in ["police", "report"]):
                probable_required = 3
            elif any(x in name for x in ["finance", "agreement", "loan"]):
                probable_required = 3
            elif any(x in name for x in ["settlement", "breakdown", "payout"]):
                probable_required = 3

            ext_priority = {
                ".txt": 4,
                ".md": 4,
                ".json": 4,
                ".eml": 4,
                ".pdf": 3,
                ".png": 2,
                ".jpg": 2,
                ".jpeg": 2,
                ".bmp": 2,
                ".tiff": 2,
                ".webp": 2,
            }.get(doc.extension, 1)

            return (probable_required, ext_priority, 0, doc.file_name)

        return sorted(unread, key=score, reverse=True)[0]

    def _default_unanalyzed_doc(self, unanalyzed: list[DocumentRecord]) -> DocumentRecord:
        def score(doc: DocumentRecord) -> tuple[int, int, int, str]:
            doc_type_priority = {
                "police_report": 6,
                "finance_agreement": 6,
                "settlement_breakdown": 6,
                "customer_reply": 3,
                "supporting_document": 2,
                "unknown": 1,
            }.get(doc.document_type, 1)

            quality_priority = {"high": 3, "medium": 2, "low": 1, None: 0}.get(doc.text_quality, 0)

            filename_boost = 0
            name = doc.file_name.lower()
            if any(x in name for x in ["police", "report", "finance", "agreement", "loan", "settlement", "breakdown"]):
                filename_boost = 2

            return (doc_type_priority, quality_priority, filename_boost, doc.file_name)

        return sorted(unanalyzed, key=score, reverse=True)[0]

    def _all_docs_processed(self, state: ClaimState) -> bool:
        for d in state.documents:
            if d.duplicate_of:
                continue
            if not d.read or not d.analyzed:
                return False
        return True

    def _already_reconciled_last(self, state: ClaimState) -> bool:
        if not state.tool_traces:
            return False
        return state.tool_traces[-1].tool == self.reconcile_tool.name

    def _mark_early_duplicate_if_any(self, state: ClaimState, document_id: str) -> None:
        target = self._get_doc(state, document_id)
        if not target.read or not target.text:
            return

        for doc in state.documents:
            if doc.document_id == target.document_id:
                continue
            if not doc.read or not doc.text:
                continue
            if target.fingerprint and doc.fingerprint and target.fingerprint == doc.fingerprint:
                target.duplicate_of = doc.file_name
                return
            if similarity(target.text[:2000], doc.text[:2000]) > 0.985:
                target.duplicate_of = doc.file_name
                return

    def _get_doc(self, state: ClaimState, document_id: str) -> DocumentRecord:
        for d in state.documents:
            if d.document_id == document_id:
                return d
        raise ValueError(f"Unknown document id: {document_id}")

    def _replace_doc(self, state: ClaimState, updated: DocumentRecord) -> None:
        for i, d in enumerate(state.documents):
            if d.document_id == updated.document_id:
                state.documents[i] = updated
                return

    def _to_result(self, state: ClaimState) -> ClaimResult:
        identified = [{"file": d.file_name, "type": d.document_type} for d in state.documents]
        duplicates = [
            {"file": d.file_name, "duplicate_of": d.duplicate_of}
            for d in state.documents if d.duplicate_of
        ]

        return ClaimResult(
            claim_id=state.claim_id,
            status=state.status,
            extracted_fields=state.resolved_fields,
            documents={
                "identified": identified,
                "missing": state.missing_document_types(),
                "duplicates": duplicates,
            },
            issues=state.issues,
            next_action=state.next_action,
            customer_message=state.customer_message,
            tools_used=state.tool_traces,
            planner_history=state.planner_history,
            reasoning_summary=state.reasoning_summary,
        )