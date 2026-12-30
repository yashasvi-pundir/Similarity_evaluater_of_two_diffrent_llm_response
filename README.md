# Hybrid LLM Response Similarity Evaluator

A Python pipeline for comparing two LLM responses to the same prompt using a **Two-Stage Hybrid Evaluation Funnel**.

Instead of trusting raw embedding similarity (which confuses shared topic with logical agreement) or paying for an LLM judge on every pair, this evaluator routes each `(resp_a, resp_b)` pair through fast, free local models first—escalating ambiguous or conflicting pairs to a structured **Atomic Claim Decomposition** judge with deterministic Python scoring.

---

## What It Reports

For pairs that enter Stage 2, the evaluator separates every bidirectional claim check into three labeled buckets with exact source/reference quotes and character spans:

- **`similar`**: Claims confirmed by the opposite response (even when paraphrased).
- **`neutral`**: Extra claims present in one response that are neither confirmed nor denied by the other.
- **`contradicting`**: Claims that directly conflict across the two responses (flags, ports, numbers, negations, or opposite instructions).
- **`similarity_percent`**: Symmetric F1 overlap (`0.0` to `100.0`) showing how much factual agreement actually exists—even when a contradiction fires.
- **`similarity`**: Strict gated score (`0.0` when any contradiction is found while `strict_contradiction_gate=True`, or raw F1 when `False`).
- **`breakdown`**: Counts and percentages across all directional checks (`similar_pct`, `neutral_pct`, `contradicting_pct`).

---

## Architecture: Fast-to-Slow Evaluation Funnel

```text
Input: (resp_a, resp_b, optional user_prompt)
  │
  ▼
[Stage 0] Exact Match (Python) ─────── Identical ──────► Return 1.0 / 100.0%
  │ Different
  ▼
[Stage 1A] Bi-Encoder Cosine Sim ───── < 0.50 ─────────► Return 0.0 / 0.0%
  │ >= 0.50 (Same Topic)
  ▼
[Stage 1B] Bidirectional NLI ───────── Entailment ─────► Return 1.0 / 100.0%
  │ Contradiction or Neutral           >= 0.90 both ways
  ▼
[Stage 2] LLM Atomic Claim Judge ──────────────────────► similar / neutral / contradicting
          + Deterministic Python F1 & Quote Spans        + similarity_percent + breakdown
```

### Stage Routing Summary

| Stage | Model / Engine | Exit Condition | Output |
| :--- | :--- | :--- | :--- |
| **Stage 0** | Pure Python | Normalized string match (`A == B`) | `1.0` (`100.0%`) |
| **Stage 1A** | `sentence-transformers/all-MiniLM-L6-v2` (Bi-Encoder) | Cosine similarity `< 0.50` | `0.0` (`0.0%`) |
| **Stage 1B** | `cross-encoder/nli-deberta-v3-small` (Cross-Encoder) | Both `A -> B` and `B -> A` entailment `>= 0.90` | `1.0` (`100.0%`) |
| **Stage 2** | `gemini-3.5-flash-lite` + Pydantic + Python F1 | Any remaining ambiguous or conflicting pair | `similar` / `neutral` / `contradicting` + `similarity_percent` |

---

## Tech Stack

- **Local Stage 1 Models:** `sentence-transformers`, `torch` (`all-MiniLM-L6-v2`, `cross-encoder/nli-deberta-v3-small`)
- **Stage 2 LLM Judge:** `google-genai` (`gemini-3.5-flash-lite`, `ThinkingLevel.MINIMAL`) with `pydantic` structured outputs
- **Config & Testing:** `python-dotenv`, `pytest`

---

## Project Structure

```text
Similarity_evaluater_of_two_diffrent_llm_response/
├── similarity_evaluator.py       # Two-stage hybrid evaluator + sample cases
├── test_similarity_evaluator.py  # Offline pytest unit test suite (mocked)
├── requirements.txt              # Project dependencies
├── .gitignore                    # Ignores .env, .venv, caches
├── .env                          # Local API key (do not commit)
└── README.md
```

---

## Quick Start

### 1. Clone the Repository

```bash
git clone [https://github.com/yashasvi-pundir/Similarity_evaluater_of_two_diffrent_llm_response.git](https://github.com/yashasvi-pundir/Similarity_evaluater_of_two_diffrent_llm_response.git)
cd Similarity_evaluater_of_two_diffrent_llm_response
```

### 2. Create a Virtual Environment & Install Dependencies

```bash
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

python -m pip install -r requirements.txt
```

### 3. Configure Your Gemini API Key

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your-actual-gemini-api-key-here
```

### 4. Run the Evaluator

```bash
python similarity_evaluator.py
```

### 5. Run the Unit Tests (Offline / No API Cost)

```bash
python -m pytest -v
```

---

## Usage

```python
import json
from similarity_evaluator import HybridSimilarityEvaluator

evaluator = HybridSimilarityEvaluator(judge_model="gemini-3.5-flash-lite")

result = evaluator.evaluate(
    resp_a="PostgreSQL 17 runs on port 5432. Start with docker compose up -d. Data uses a named volume.",
    resp_b="PostgreSQL 17 listens on port 5432. Start with docker compose up. Caching uses Redis.",
    user_prompt="How do I run the database container for this project?",
    low_sim_threshold=0.50,
    high_entailment_threshold=0.90,
    strict_contradiction_gate=True,
    force_stage2=False,
)
print(json.dumps(result, indent=2))
```

- Set **`strict_contradiction_gate=False`** if you want `similarity` to equal `f1_similarity` even when contradictions occur.
- Set **`force_stage2=True`** when debugging to bypass local Stage 0/1A/1B exits and retrieve claim-level quotes.

### Example Output (Stage 2)

```json
{
  "stage_stopped": "Stage 2 (LLM-as-a-Judge Atomic Claims)",
  "cosine_similarity": 0.84,
  "similarity": 0.0,
  "similarity_percent": 33.3,
  "details": {
    "f1_similarity": 0.3333,
    "recall_a": 0.3333,
    "recall_b": 0.3333,
    "has_contradiction": true,
    "breakdown": {
      "counts": {
        "similar": 2,
        "neutral": 2,
        "contradicting": 2,
        "total_checks": 6
      },
      "percentages": {
        "similar_pct": 33.3,
        "neutral_pct": 33.3,
        "contradicting_pct": 33.3
      }
    },
    "similar": [
      {
        "direction": "A->B",
        "claim": "PostgreSQL 17 runs on port 5432.",
        "status": "supported",
        "quote_in_source": "PostgreSQL 17 runs on port 5432",
        "quote_in_reference": "PostgreSQL 17 listens on port 5432",
        "reason": "Both confirm PostgreSQL 17 on port 5432.",
        "source_span": { "start": 0, "end": 31 },
        "reference_span": { "start": 0, "end": 35 }
      }
    ],
    "neutral": [
      {
        "direction": "A->B",
        "claim": "Data uses a named volume.",
        "status": "neutral",
        "quote_in_source": "Data uses a named volume",
        "quote_in_reference": "",
        "reason": "Reference does not mention storage volumes.",
        "source_span": { "start": 66, "end": 90 },
        "reference_span": null
      }
    ],
    "contradicting": [
      {
        "direction": "A->B",
        "claim": "Start with docker compose up -d.",
        "status": "contradicted",
        "quote_in_source": "docker compose up -d",
        "quote_in_reference": "docker compose up",
        "reason": "Reference omits the detached -d flag.",
        "source_span": { "start": 44, "end": 64 },
        "reference_span": { "start": 48, "end": 65 }
      }
    ]
  }
}
```