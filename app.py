from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

from src.agent import ClaimsRuntimeAgent
from src.config import Settings

st.set_page_config(page_title="Claims Runtime Agent", layout="wide")
st.title("Claims Runtime Agent")

claims_root = st.text_input("Claims root", value="data/claims")
planner_model = st.text_input("Planner model", value="mistral:7b")
extractor_fallback_model = st.text_input("Extractor fallback model", value="mistral:7b")
ollama_url = st.text_input("Ollama URL", value="http://localhost:11434")

use_llm_extractor_fallback = st.checkbox("Use LLM extractor fallback", value=False)
refresh_cache = st.checkbox("Refresh cache", value=False)

settings = Settings(
    claims_root=claims_root,
    planner_model=planner_model,
    extractor_fallback_model=extractor_fallback_model,
    ollama_url=ollama_url,
    
    use_llm_extractor_fallback=use_llm_extractor_fallback,
    refresh_cache=refresh_cache,
)


@st.cache_resource
def get_agent(settings_dict: dict) -> ClaimsRuntimeAgent:
    settings_obj = Settings(**settings_dict)
    return ClaimsRuntimeAgent(settings_obj)


agent = get_agent(settings.model_dump())

claim_options = []
if os.path.isdir(claims_root):
    claim_options = sorted(
        [
            x for x in os.listdir(claims_root)
            if os.path.isdir(os.path.join(claims_root, x)) and x != "outputs"
        ]
    )

claim_id = st.selectbox("Claim", claim_options if claim_options else ["No claims found"])

col1, col2 = st.columns(2)

with col1:
    if st.button("Process claim"):
        if claim_options:
            result = agent.process_claim(
                f"{claims_root}/{claim_id}",
                use_cache=not refresh_cache,
            )
            st.session_state["claim_result"] = result.model_dump(mode="json")

    reply = st.text_area("Customer reply")
    if st.button("Process reply"):
        if claim_options and reply.strip():
            result = agent.process_claim(
                f"{claims_root}/{claim_id}",
                runtime_reply_text=reply.strip(),
                runtime_reply_name="streamlit_runtime_reply.txt",
                use_cache=False,
            )
            st.session_state["claim_result"] = result.model_dump(mode="json")

with col2:
    if st.button("Process all claims"):
        result = agent.process_all_claims(claims_root, use_cache=not refresh_cache)
        st.session_state["batch_result"] = result.model_dump(mode="json")

if "claim_result" in st.session_state:
    st.subheader("Claim result")
    st.json(st.session_state["claim_result"])

if "batch_result" in st.session_state:
    st.subheader("Batch result")
    st.json(st.session_state["batch_result"])

outputs_root = Path(claims_root) / "outputs"
st.subheader("Output folder")

if outputs_root.exists():
    output_files = [str(path) for path in sorted(outputs_root.rglob("*.json"))]
    if output_files:
        st.code("\n".join(output_files))
    else:
        st.info("Output folder exists, but no JSON files were found yet.")
else:
    st.info("No outputs folder yet. It will appear after processing a claim or running batch mode.")