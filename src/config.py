from __future__ import annotations

from pydantic import BaseModel, Field


class Settings(BaseModel):
    claims_root: str = "data/claims"
    ollama_url: str = "http://localhost:11434"

    planner_model: str = "mistral:7b"
    extractor_fallback_model: str = "mistral:7b"

    tesseract_cmd: str | None = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    tessdata_prefix: str | None = r"C:\Program Files\Tesseract-OCR\tessdata"

    ollama_timeout_seconds: int = 180

    max_steps: int = 8
    max_doc_chars: int = 2500
    stagnation_limit: int = 2
    recent_action_window: int = 2

    use_llm_extractor_fallback: bool = False
    heuristic_success_min_evidence: int = 1
    refresh_cache: bool = False

    required_document_types: list[str] = Field(
        default_factory=lambda: ["police_report", "finance_agreement", "settlement_breakdown"]
    )
    #added souce weights based on the input data
    field_source_weights: dict[str, dict[str, int]] = Field(
        default_factory=lambda: {
            "vin": {
                "finance_agreement": 5,
                "police_report": 4,
                "settlement_breakdown": 3,
                "customer_reply": 2,
                "supporting_document": 1,
                "unknown": 1,
            },
            "date_of_loss": {
                "police_report": 5,
                "settlement_breakdown": 4,
                "customer_reply": 2,
                "supporting_document": 1,
                "finance_agreement": 1,
                "unknown": 1,
            },
            "insurance_payout": {
                "settlement_breakdown": 5,
                "supporting_document": 2,
                "customer_reply": 1,
                "unknown": 1,
            },
            "loan_balance": {
                "finance_agreement": 5,
                "settlement_breakdown": 4,
                "supporting_document": 2,
                "customer_reply": 1,
                "unknown": 1,
            },
        }
    )