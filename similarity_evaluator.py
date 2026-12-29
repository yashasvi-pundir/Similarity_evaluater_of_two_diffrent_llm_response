import os
from typing import Literal
import torch
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer, CrossEncoder, util
from google import genai
from google.genai import types

load_dotenv()  # Automatically loads GEMINI_API_KEY from .env


# ==========================================
# Pydantic Schemas for Stage 2 (LLM Judge)
# ==========================================

class ClaimList(BaseModel):
    claims: list[str] = Field(
        description="List of standalone, atomic factual claims extracted from the text."
    )


class ClaimVerdict(BaseModel):
    claim: str
    status: Literal["supported", "contradicted", "missing"]
    reason: str = Field(description="Brief 1-sentence justification.")


class VerificationReport(BaseModel):
    verdicts: list[ClaimVerdict]


# ==========================================
# Two-Stage Hybrid Evaluator
# ==========================================

class HybridSimilarityEvaluator:
    def __init__(
        self,
        judge_model: str = "gemini-3.5-flash-lite",
        api_key: str | None = None,
    ):
        print("Loading Stage 1 local models...")
        self.bi_encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        self.nli_encoder = CrossEncoder("cross-encoder/nli-deberta-v3-small")
        # Label order for cross-encoder/nli-deberta-v3-small
        self.nli_labels = ["contradiction", "entailment", "neutral"]

        resolved_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not resolved_key:
            raise ValueError(
                "Missing API key. Set GEMINI_API_KEY in .env / environment, "
                "or pass api_key='...' to HybridSimilarityEvaluator()."
            )

        self.client = genai.Client(api_key=resolved_key)
        self.judge_model = judge_model

    # ---------- STAGE 1A: Bi-Encoder ----------
    def _semantic_similarity(self, resp_a: str, resp_b: str) -> float:
        emb = self.bi_encoder.encode([resp_a, resp_b], convert_to_tensor=True)
        score = util.cos_sim(emb[0], emb[1]).item()
        return round(score, 4)

    # ---------- STAGE 1B: Bidirectional NLI ----------
    def _bidirectional_nli(self, resp_a: str, resp_b: str) -> dict:
        logits = self.nli_encoder.predict([(resp_a, resp_b), (resp_b, resp_a)])
        probs = torch.softmax(torch.tensor(logits), dim=1).numpy()

        a_to_b = dict(zip(self.nli_labels, [round(float(p), 4) for p in probs[0]]))
        b_to_a = dict(zip(self.nli_labels, [round(float(p), 4) for p in probs[1]]))
        return {"a_to_b": a_to_b, "b_to_a": b_to_a}

    # ---------- STAGE 2: Atomic Claim Judge ----------
    def _extract_claims(self, text: str) -> list[str]:
        prompt = (
            "Break the following text into minimal, standalone, atomic factual claims. "
            "Resolve all pronouns (it, they, this) so each claim makes sense on its own.\n\n"
            f"Text:\n{text}"
        )
        res = self.client.models.generate_content(
            model=self.judge_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.0,
                response_mime_type="application/json",
                response_schema=ClaimList,
            ),
        )
        return res.parsed.claims

    def _verify_claims_against_text(
        self, claims: list[str], reference_text: str
    ) -> list[ClaimVerdict]:
        if not claims:
            return []

        claims_formatted = "\n".join(f"- {c}" for c in claims)
        prompt = (
            "For each claim below, check whether the Reference Text:\n"
            "- 'supported': explicitly states or logically entails the claim.\n"
            "- 'contradicted': directly conflicts with the claim.\n"
            "- 'missing': does not mention or address the claim.\n\n"
            f"Reference Text:\n{reference_text}\n\n"
            f"Claims to verify:\n{claims_formatted}"
        )
        res = self.client.models.generate_content(
            model=self.judge_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.0,
                response_mime_type="application/json",
                response_schema=VerificationReport,
            ),
        )
        return res.parsed.verdicts

    def _atomic_claim_judge(self, resp_a: str, resp_b: str) -> dict:
        claims_a = self._extract_claims(resp_a)
        claims_b = self._extract_claims(resp_b)

        # Cross-check both directions
        a_in_b = self._verify_claims_against_text(claims_a, resp_b)
        b_in_a = self._verify_claims_against_text(claims_b, resp_a)

        # Deterministic Python scoring (not guessed by the LLM)
        supported_a = sum(1 for v in a_in_b if v.status == "supported")
        supported_b = sum(1 for v in b_in_a if v.status == "supported")

        recall_a = supported_a / len(a_in_b) if a_in_b else 1.0
        recall_b = supported_b / len(b_in_a) if b_in_a else 1.0
        f1_score = (
            (2 * recall_a * recall_b) / (recall_a + recall_b)
            if (recall_a + recall_b) > 0
            else 0.0
        )

        contradictions = [
            v.model_dump() for v in (a_in_b + b_in_a) if v.status == "contradicted"
        ]
        missing_in_b = [v.claim for v in a_in_b if v.status == "missing"]
        missing_in_a = [v.claim for v in b_in_a if v.status == "missing"]

        return {
            "f1_similarity": round(f1_score, 4),
            "has_contradiction": len(contradictions) > 0,
            "contradictions": contradictions,
            "only_in_a": missing_in_b,
            "only_in_b": missing_in_a,
        }

    # ---------- MAIN PIPELINE ----------
    def evaluate(
        self,
        resp_a: str,
        resp_b: str,
        low_sim_threshold: float = 0.50,
        high_entailment_threshold: float = 0.90,
    ) -> dict:
        # Stage 0: Exact Match
        if resp_a.strip().lower() == resp_b.strip().lower():
            return {"stage_stopped": "Stage 0 (Exact Match)", "similarity": 1.0}

        # Stage 1A: Semantic Filter
        cos_sim = self._semantic_similarity(resp_a, resp_b)
        if cos_sim < low_sim_threshold:
            return {
                "stage_stopped": "Stage 1A (Semantic Filter - Unrelated)",
                "cosine_similarity": cos_sim,
                "similarity": 0.0,
            }

        # Stage 1B: Bidirectional NLI Filter
        nli = self._bidirectional_nli(resp_a, resp_b)
        if (
            nli["a_to_b"]["entailment"] >= high_entailment_threshold
            and nli["b_to_a"]["entailment"] >= high_entailment_threshold
        ):
            return {
                "stage_stopped": "Stage 1B (NLI Filter - Paraphrased Equivalent)",
                "cosine_similarity": cos_sim,
                "nli": nli,
                "similarity": 1.0,
            }

        # Stage 2: Gray-area or Contradiction -> Escalate to LLM Judge
        judge_result = self._atomic_claim_judge(resp_a, resp_b)
        final_score = 0.0 if judge_result["has_contradiction"] else judge_result["f1_similarity"]

        return {
            "stage_stopped": "Stage 2 (LLM-as-a-Judge Atomic Claims)",
            "cosine_similarity": cos_sim,
            "nli": nli,
            "similarity": final_score,
            "details": judge_result,
        }


# ==========================================
# Quick Test Run
# ==========================================
if __name__ == "__main__":
    # Reads GEMINI_API_KEY from .env automatically, OR pass api_key="your-key" directly
    evaluator = HybridSimilarityEvaluator(
        judge_model="gemini-3.5-flash-lite",
        # api_key="AIza...",  # Uncomment only for quick local testing (don't commit to Git)
    )

    test_cases = [
        (
            "Case 1: Unrelated",
            "Python uses indentation to define code blocks.",
            "Mount Everest is the highest mountain on Earth.",
        ),
        (
            "Case 2: Paraphrase",
            "The API request succeeded with a 200 status code.",
            "The server returned status 200, meaning the API call was successful.",
        ),
        (
            "Case 3: Subtle Contradiction + Extra Detail",
            "To start the database, run docker compose up -d. It exposes port 5432.",
            "Boot up the container using docker compose up. Note that port 5432 is closed by default.",
        ),
    ]

    for title, a, b in test_cases:
        print(f"\n--- {title} ---")
        result = evaluator.evaluate(a, b)
        print(result)