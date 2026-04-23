from __future__ import annotations

from src.models import ClaimState


class DraftCustomerMessageTool:
    name = "draft_customer_message"

    def run(self, state: ClaimState) -> str:
        lines = [f"Hello, we reviewed claim {state.claim_id}."]

        missing_docs = state.missing_document_types()
        if missing_docs:
            lines.append(
                "We still need the following required documents: "
                + ", ".join(x.replace("_", " ") for x in missing_docs)
                + "."
            )

        missing_fields = [
            x.description.replace("Missing required field: ", "")
            for x in state.issues
            if x.type == "missing" and x.description.startswith("Missing required field:")
        ]
        if missing_fields:
            lines.append(
                "We could not confirm these required details yet: "
                + ", ".join(sorted(set(missing_fields)))
                + "."
            )

        inconsistencies = [x for x in state.issues if x.type == "inconsistency"]
        if inconsistencies:
            lines.append("We found some information that does not match across the documents you submitted.")
            for issue in inconsistencies[:2]:
                lines.append(f"- {issue.description}: {issue.details}")

        invalids = [x for x in state.issues if x.type == "invalid"]
        if invalids:
            lines.append("Some values looked incomplete or invalid.")
            for issue in invalids[:2]:
                lines.append(f"- {issue.description}: {issue.details}")

        if state.status == "incomplete":
            lines.append("Please send the missing document(s) or clarify the missing information so we can continue.")
        elif state.status == "needs_review":
            lines.append("If you can clarify the items above, it may help us avoid manual review.")

        lines.append("Thank you.")
        return "\n".join(lines)