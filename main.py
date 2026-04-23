from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.agent import ClaimsRuntimeAgent
from src.config import Settings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Runtime-agentic insurance claims processor")
    parser.add_argument("--mode", choices=["one", "all", "chat"], default="one")
    parser.add_argument("--claims-root", default="data/claims")
    parser.add_argument("--claim", help="Claim folder path or claim id")
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument("--planner-model", default="mistral:7b")
    parser.add_argument("--extractor-model", default="mistral:7b")
    parser.add_argument(
        "--tesseract-cmd",
        default=r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    )
    parser.add_argument(
        "--tessdata-prefix",
        default=r"C:\Program Files\Tesseract-OCR\tessdata",
    )
    parser.add_argument("--refresh-cache", action="store_true")
    return parser


def resolve_claim_path(claims_root: str, claim_arg: str | None) -> str:
    if not claim_arg:
        raise ValueError("--claim is required for mode one/chat")
    p = Path(claim_arg)
    if p.exists():
        return str(p)
    return str(Path(claims_root) / claim_arg)


def run_one(agent: ClaimsRuntimeAgent, claim_path: str) -> None:
    result = agent.process_claim(claim_path, use_cache=not agent.settings.refresh_cache)
    print(json.dumps(result.model_dump(mode="json"), indent=2))


def run_all(agent: ClaimsRuntimeAgent, claims_root: str) -> None:
    result = agent.process_all_claims(claims_root, use_cache=not agent.settings.refresh_cache)
    print(json.dumps(result.model_dump(mode="json"), indent=2))


def run_chat(agent: ClaimsRuntimeAgent, claim_path: str) -> None:
    print("Processing original claim first...\n")
    result = agent.process_claim(claim_path, use_cache=False)
    print(json.dumps(result.model_dump(mode="json"), indent=2))

    counter = 1
    while True:
        if result.next_action.type == "finalize":
            print("\nClaim is ready to finalize.")
            break

        text = input("\nCustomer reply (or 'exit'): ").strip()
        if text.lower() in {"exit", "quit"}:
            break

        result = agent.process_claim(
            claim_path,
            runtime_reply_text=text,
            runtime_reply_name=f"runtime_customer_reply_{counter}.txt",
            use_cache=False,
        )
        counter += 1
        print(json.dumps(result.model_dump(mode="json"), indent=2))


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    settings = Settings(
        claims_root=args.claims_root,
        ollama_url=args.ollama_url,
        planner_model=args.planner_model,
        extractor_fallback_model=args.extractor_model,
        tesseract_cmd=args.tesseract_cmd,
        tessdata_prefix=args.tessdata_prefix,
        refresh_cache=args.refresh_cache,
    )
    agent = ClaimsRuntimeAgent(settings)

    if args.mode == "all":
        run_all(agent, args.claims_root)
        return

    claim_path = resolve_claim_path(args.claims_root, args.claim)

    if args.mode == "chat":
        run_chat(agent, claim_path)
    else:
        run_one(agent, claim_path)


if __name__ == "__main__":
    main()