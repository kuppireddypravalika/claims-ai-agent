# AI Claims Processing Agent

This project is my solution for the AI Engineer take-home assignment.  
The goal was to build a system that can process insurance claim documents, extract key fields, validate them across documents, and decide the next step.

I focused on building something that is simple, explainable, and works reliably on a local CPU setup, while still satisfying the requirements.

---

## Approach and Architecture

I implemented a **hybrid runtime agent architecture**.

Instead of building a fully LLM-driven agent or a fixed pipeline, I designed a system that:
- maintains an explicit claim state
- selects tools at runtime
- uses deterministic logic for obvious steps
- uses an LLM planner only when multiple valid choices exist

A fully planner-driven system was too slow and unstable on CPU with local Ollama models.  
A fully static pipeline did not satisfy the requirement of runtime decision making.

So I chose a balanced approach:
- deterministic routing for simple cases
- LLM only when needed

This keeps the system both **agentic and practical**.

---

## System Flow

For each claim:

1. Load all documents into a `ClaimState`
2. Process documents step by step:
   - read document
   - extract evidence
3. Once all documents are processed:
   - reconcile evidence across documents
4. Decide final action:
   - `complete` → finalize
   - `incomplete` → message customer
   - `needs_review` → escalate
5. Cache the result for reuse

---

## Tool Design

I intentionally kept the number of tools small and focused.  
Instead of breaking everything into many tiny components, I wanted each tool to represent a clear step in the claim processing workflow. This made the system easier to reason about and also easier to debug.

Each tool has a specific responsibility, and together they cover the full lifecycle of processing a claim.

### `read_document`

This is the entry point for all documents.

It is responsible for handling different file formats and converting them into usable text.  
Since claim data can come in multiple formats, this tool supports:
- plain text files
- PDFs
- images

For PDFs, it first attempts native text extraction, and only falls back to OCR if the text quality is poor.  
For images, it directly uses OCR with some preprocessing.

I designed this tool carefully because everything else in the system depends on the quality of the extracted text.

---

### `extract_document_evidence`

This tool is responsible for pulling structured information from each document.

It extracts the key fields required for the assignment:
- VIN
- date of loss
- insurance payout
- loan balance

The extraction is primarily deterministic. I used a combination of:
- regex patterns
- keyword cues
- filename-based hints

I did experiment with LLM-based extraction, but I kept it as an optional fallback and disabled it by default. On a CPU-based setup, deterministic extraction was more reliable and much faster.

---

### `reconcile_claim_evidence`

Once all documents are processed, this tool brings everything together.

It takes all extracted evidence and:
- validates values
- detects duplicates
- identifies inconsistencies across documents
- selects the best supported value

The final claim status is also decided here.

I chose to keep this logic fully deterministic because this step needs to be explainable and predictable. It is easier to trust and debug compared to an LLM-driven approach.

---

### `draft_customer_message`

If the claim is incomplete, this tool generates a simple message to the customer.

The message is based on:
- missing documents
- missing fields
- inconsistencies

I kept this simple on purpose. The goal was to clearly communicate what is missing rather than generate overly complex responses.

---

### `prioritize_claims`

After processing all claims, this tool ranks them based on readiness.

Claims that are complete are prioritized first, followed by those that need review, and then incomplete ones.  

---

## Runtime Decision Policy

The agent  decides what to do next based on the current state of the claim.

This was one of the key design choices in the project.

If there is only one obvious next step, the system handles it deterministically.  
For example, if there is only one unread document, it simply reads it.

However, when multiple valid options exist (for example, multiple unread or unanalyzed documents), the system uses the planner LLM to decide which one to process next.

 the behavior is:

- If one unread document exists → read it
- If multiple unread documents exist → planner decides
- If one unanalyzed document exists → extract from it
- If multiple exist → planner decides
- After all documents are processed → reconcile
- Final step → choose action based on claim status

This approach allowed me to keep the system runtime-driven (as required), while avoiding unnecessary LLM calls. It also made the system more stable when running on CPU with local models.

---

## OCR and Document Handling

Handling messy inputs was an important part of this project.

- PDFs → native text first, then OCR fallback
- Images → OCR with preprocessing
- Preprocessing includes:
  - grayscale conversion
  - contrast enhancement
  - sharpening
  - thresholding
  - rotation fallback

This system is designed to run on **CPU only**, so I avoided heavy OCR models and focused on improving reliability with preprocessing.

---

## Extraction Strategy

Extraction is **deterministic-first**.

I used:
- regex patterns
- document-specific keyword cues
- filename priors
- normalization for dates and amounts

This approach is:
- faster
- easier to debug
- more consistent on local runs

LLM extraction fallback is available but disabled by default due to latency and instability on CPU.

---

## Validation and Reconciliation

After extraction, all evidence is combined and validated.

The system:
- removes duplicate documents
- validates field formats
- detects inconsistencies across documents
- selects the best value using:
  - number of supporting documents
  - document type weights
  - confidence scores

Final status is decided as:

- **complete** → everything valid and consistent  
- **incomplete** → missing documents or fields  
- **needs_review** → conflicts or low confidence  

---

## Output and Caching

Each claim produces structured JSON output with:
- extracted fields
- document classification
- issues
- next action
- tool traces

Outputs are saved to:
 data/claims/outputs/<claim_id>/claim_result.json
 data/claims/outputs/batch_result.json


Caching helps avoid:
- re-running OCR
- repeated LLM calls
- unnecessary recomputation

---

## How to Run

Process one claim:
python main.py --mode one --claim CLM-001


Process all claims:

python main.py --mode all


Interactive mode:

python main.py --mode chat --claim CLM-001


Run UI:

streamlit run app.py

## challenges 
Handling messy and incomplete inputs was one of the main challenges in this problem. Each claim have different files and in different formats, I feel that make the pobelm challenging.
One other thing is working on limitted resources.

## Time Taken
Initially, I experimented with a more fully agentic, planner-driven loop where the LLM decided every step. However, running this on a CPU-only setup with local Ollama models made the system slow and unstable, especially with repeated planner calls.

Because of this, I shifted to a hybrid approach:
- deterministic routing for simple, obvious steps
- LLM planner only when multiple valid next actions exist

This change made the system significantly more reliable and faster.

Overall, the implementation took longer than initially expected (around 5 hours) because I spent time exploring and validating these design tradeoffs before settling on a stable  solution.
