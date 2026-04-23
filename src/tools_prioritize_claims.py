from __future__ import annotations

from src.models import ClaimResult, PrioritizedClaim


class PrioritizeClaimsTool:
    name = "prioritize_claims"

    def run(self, claims: list[ClaimResult]) -> list[PrioritizedClaim]:
        ranked = sorted(claims, key=self._score, reverse=True)
        return [PrioritizedClaim(claim_id=c.claim_id, reason=self._reason(c)) for c in ranked]

    def _score(self, claim: ClaimResult) -> int:
        base = {"complete": 100, "needs_review": 50, "incomplete": 10}[claim.status]
        high_conf = sum(3 for x in claim.extracted_fields.values() if x.value and x.confidence == "high")
        penalty = len(claim.issues) * 3
        return base + high_conf - penalty

    def _reason(self, claim: ClaimResult) -> str:
        if claim.status == "complete":
            return "All required documents and fields appear ready for finalization."
        if claim.status == "needs_review":
            return "Mostly processed, but manual review is needed because of conflicting or uncertain evidence."
        return "Still incomplete because key documents or fields are missing."