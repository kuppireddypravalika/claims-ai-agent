from __future__ import annotations

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field


Confidence = Literal["high", "medium", "low"]
ClaimStatus = Literal["complete", "incomplete", "needs_review"]
ActionType = Literal[
    "read_document",
    "extract_document_evidence",
    "inspect_customer_reply",
    "reconcile_claim_evidence",
    "draft_customer_message",
    "finalize",
    "escalate",
    "stop",
]


class ToolTrace(BaseModel):
    step: int
    tool: str
    why: str
    input_summary: dict = Field(default_factory=dict)
    output_summary: dict = Field(default_factory=dict)


class PlannerDecision(BaseModel):
    thought: str
    action: ActionType
    arguments: dict = Field(default_factory=dict)


class EvidenceItem(BaseModel):
    field_name: Literal["vin", "date_of_loss", "insurance_payout", "loan_balance"]
    value: str
    normalized_value: str
    confidence: Confidence
    source: str
    document_type: str
    reason: Optional[str] = None
    context: Optional[str] = None
    valid: Optional[bool] = None


class ResolvedField(BaseModel):
    value: Optional[str] = None
    confidence: Optional[Confidence] = None
    source: Optional[str] = None
    reason: Optional[str] = None
    supporting_documents: List[str] = Field(default_factory=list)


class Issue(BaseModel):
    type: Literal["missing", "invalid", "inconsistency", "low_confidence", "duplicate", "review"]
    description: str
    details: Optional[str] = None
    documents: List[str] = Field(default_factory=list)


class NextAction(BaseModel):
    type: Literal["finalize", "message_customer", "escalate", "continue_processing", "stop"]
    message: Optional[str] = None


class DocumentRecord(BaseModel):
    document_id: str
    file_name: str
    path: str
    extension: str
    read: bool = False
    analyzed: bool = False
    text: str = ""
    read_method: Optional[str] = None
    text_quality: Optional[Confidence] = None
    fingerprint: Optional[str] = None
    document_type: str = "unknown"
    document_confidence: Optional[Confidence] = None
    duplicate_of: Optional[str] = None
    summary: Optional[str] = None
    warnings: List[str] = Field(default_factory=list)
    evidence: List[EvidenceItem] = Field(default_factory=list)
    cleaned_reply_body: Optional[str] = None


class ClaimState(BaseModel):
    claim_id: str
    claim_path: str
    required_document_types: List[str]
    documents: List[DocumentRecord] = Field(default_factory=list)
    evidence_pool: Dict[str, List[EvidenceItem]] = Field(
        default_factory=lambda: {
            "vin": [],
            "date_of_loss": [],
            "insurance_payout": [],
            "loan_balance": [],
        }
    )
    resolved_fields: Dict[str, ResolvedField] = Field(
        default_factory=lambda: {
            "vin": ResolvedField(),
            "date_of_loss": ResolvedField(),
            "insurance_payout": ResolvedField(),
            "loan_balance": ResolvedField(),
        }
    )
    issues: List[Issue] = Field(default_factory=list)
    status: ClaimStatus = "incomplete"
    next_action: NextAction = Field(default_factory=lambda: NextAction(type="continue_processing"))
    customer_message: Optional[str] = None
    reasoning_summary: Optional[str] = None
    planner_history: List[PlannerDecision] = Field(default_factory=list)
    tool_traces: List[ToolTrace] = Field(default_factory=list)
    step_count: int = 0
    state_hash_history: List[str] = Field(default_factory=list)

    def missing_document_types(self) -> list[str]:
        identified = {d.document_type for d in self.documents if d.document_type in self.required_document_types}
        return [x for x in self.required_document_types if x not in identified]


class ClaimResult(BaseModel):
    claim_id: str
    status: ClaimStatus
    extracted_fields: Dict[str, ResolvedField]
    documents: dict
    issues: List[Issue]
    next_action: NextAction
    customer_message: Optional[str] = None
    tools_used: List[ToolTrace]
    planner_history: List[PlannerDecision]
    reasoning_summary: Optional[str] = None


class PrioritizedClaim(BaseModel):
    claim_id: str
    reason: str


class BatchResult(BaseModel):
    claims: List[ClaimResult]
    processing_order: List[PrioritizedClaim]