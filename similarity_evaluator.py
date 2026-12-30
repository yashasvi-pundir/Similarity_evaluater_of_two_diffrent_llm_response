import json
import re
import time
from typing import Any, Literal

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, Field

load_dotenv()

_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
_MINIMAL_THINKING_MODELS = {
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-helium",
    "gemini-3.6-flash",
}
DEFAULT_FALLBACK_MODELS = (
    "gemini-helium",
    "gemini-3.1-flash-lite",
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
)


# ---------------------------------------------------------------------------
# Stage 2 Pydantic Schemas
# ---------------------------------------------------------------------------

class ClaimList(BaseModel):
    claims: list[str] = Field(
        default_factory=list,
        description="Standalone, verifiable atomic factual claims with pronouns resolved.",
    )


class ClaimVerdict(BaseModel):
    claim: str = Field(description="The atomic claim being verified.")
    status: Literal["supported", "minor_diff", "neutral", "contradicted"] = Field(
        description=(
            "supported: confirmed by REFERENCE (even if paraphrased or synonymous); "
            "minor_diff: adjacent/close soft descriptor or slight wording shift without direct incompatibility (e.g., average height vs. medium-tall); "
            "neutral: present in SOURCE only, neither confirmed nor denied by REFERENCE; "
            "contradicted: clearly incompatible or directly conflicting with REFERENCE."
        )
    )
    quote_in_source: str = Field(
        default="",
        description="Short exact substring copied from SOURCE showing where this claim appears.",
    )
    quote_in_reference: str = Field(
        default="",
        description="Short exact substring copied from REFERENCE that matches, slightly differs from, or contradicts the claim; empty string if neutral.",
    )
    reason: str = Field(description="Brief reason for this verdict.")


class VerificationReport(BaseModel):
    verdicts: list[ClaimVerdict] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _find_span(text: str, quote: str) -> dict[str, int] | None:
    """Locate a quote inside text using Python string search (case-insensitive fallback)."""
    if not quote:
        return None
    idx = text.find(quote)
    if idx == -1:
        idx = text.lower().find(quote.lower())
    if idx == -1:
        return None
    return {"start": idx, "end": idx + len(quote)}


# ---------------------------------------------------------------------------
# Hybrid Two-Stage Evaluator
# ---------------------------------------------------------------------------

class HybridSimilarityEvaluator:
    def __init__(
        self,
        judge_model: str = "gemini-3.5-flash-lite",
        fallback_models: tuple[str, ...] | list[str] | None = None,
        bi_encoder_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        nli_model_name: str = "cross-encoder/nli-deberta-v3-small",
        bi_encoder: Any = None,
        nli_model: Any = None,
        client: Any = None,
    ):
        self.judge_model = judge_model
        extras = DEFAULT_FALLBACK_MODELS if fallback_models is None else fallback_models
        self.model_chain = list(dict.fromkeys([judge_model, *extras]))
        self.bi_encoder = bi_encoder
        self.nli_model = nli_model
        self.client = client

        if self.bi_encoder is None or self.nli_model is None:
            from sentence_transformers import CrossEncoder, SentenceTransformer

            print("Loading Stage 1 local models...", flush=True)
            if self.bi_encoder is None:
                self.bi_encoder = SentenceTransformer(bi_encoder_name)
            if self.nli_model is None:
                self.nli_model = CrossEncoder(nli_model_name)

        if self.client is None:
            self.client = genai.Client()  # Reads GEMINI_API_KEY from environment

    def _cosine_similarity(self, text_a: str, text_b: str) -> float:
        embeddings = self.bi_encoder.encode([text_a, text_b], normalize_embeddings=True)
        return float(sum(float(a) * float(b) for a, b in zip(embeddings[0], embeddings[1])))

    def _nli_scores(self, premise: str, hypothesis: str) -> dict[str, float]:
        probs = self.nli_model.predict([(premise, hypothesis)], apply_softmax=True)[0]
        model_cfg = getattr(getattr(self.nli_model, "model", None), "config", None)
        id2label = getattr(model_cfg, "id2label", None) or {
            0: "contradiction",
            1: "entailment",
            2: "neutral",
        }

        scores = {"contradiction": 0.0, "entailment": 0.0, "neutral": 0.0}
        for idx, prob in enumerate(probs):
            label = str(id2label.get(idx, id2label.get(str(idx), ""))).lower()
            if label in scores:
                scores[label] = round(float(prob), 4)
        return scores

    def _build_thinking_config(
        self, model: str, response_schema: type[BaseModel]
    ) -> types.GenerateContentConfig:
        level = (
            types.ThinkingLevel.MINIMAL
            if model in _MINIMAL_THINKING_MODELS
            else types.ThinkingLevel.LOW
        )
        return types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=response_schema,
            thinking_config=types.ThinkingConfig(thinking_level=level),
        )

    def _generate_structured(self, prompt: str, response_schema: type[BaseModel]) -> str:
        last_exc: Exception | None = None
        for idx, model in enumerate(self.model_chain):
            try:
                response = self.client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=self._build_thinking_config(model, response_schema),
                )
                return response.text
            except errors.APIError as exc:
                last_exc = exc
                status = getattr(exc, "code", None)
                has_next = idx < len(self.model_chain) - 1
                if status in _RETRYABLE_STATUS_CODES and has_next:
                    next_model = self.model_chain[idx + 1]
                    print(
                        f"[Stage 2] {model} returned HTTP {status}; "
                        f"falling back to {next_model}...",
                        flush=True,
                    )
                    time.sleep(2)
                    continue
                raise
        raise RuntimeError("No judge models available.") from last_exc

    def _extract_claims(self, text: str, user_prompt: str | None = None) -> list[str]:
        prompt_section = f"Original User Prompt:\n{user_prompt}\n\n" if user_prompt else ""
        extraction_prompt = (
            f"{prompt_section}"
            "Break the RESPONSE into minimal, standalone, verifiable factual claims.\n"
            "- Resolve pronouns so each claim makes sense on its own.\n"
            "- Put only ONE attribute, item, requirement, or exclusion per claim "
            "(split comma-separated lists, traits, outfits, or negative constraints into separate claims).\n"
            "- Preserve exact CLI flags, numbers, ports, versions, colors, and negations.\n"
            "- Ignore pure filler or pleasantries.\n\n"
            f"RESPONSE:\n{text}"
        )

        raw = self._generate_structured(extraction_prompt, ClaimList)
        return ClaimList.model_validate_json(raw).claims

    def _verify_claims_against_text(
        self,
        claims: list[str],
        source_text: str,
        reference_text: str,
        user_prompt: str | None = None,
    ) -> list[ClaimVerdict]:
        if not claims:
            return []

        prompt_section = f"Original User Prompt:\n{user_prompt}\n\n" if user_prompt else ""
        judge_prompt = (
            f"{prompt_section}"
            "Verify every claim extracted from SOURCE against REFERENCE.\n\n"
            "Rules:\n"
            "- Mark as supported if REFERENCE confirms the same fact (including paraphrases "
            "or minor stylistic synonyms with no factual difference).\n"
            "- Mark as minor_diff for adjacent, soft, or slightly shifted qualitative descriptors "
            "that remain reasonably compatible rather than mutually exclusive "
            "(e.g., 'average height' vs. 'medium-tall', 'lean' vs. 'average build', "
            "'short trimmed beard' vs. 'short full beard', 'worn' vs. 'weathered', "
            "or 'biblical-world texturing' vs. 'biblical storybook textures'). "
            "Use minor_diff when two descriptions are close in degree or phrasing, NOT contradicted.\n"
            "- Mark as neutral if REFERENCE simply omits the detail or extra adjective without "
            "conflicting—do not mark omissions as contradicted.\n"
            "- Mark as contradicted ONLY for clearly incompatible facts "
            "(e.g., 'short' vs. 'tall', 'deep maroon' vs. 'walnut-brown', 'open' vs. 'closed', "
            "different exact numbers/ports/versions, negations, or differing CLI flags/instructions "
            "that change behavior).\n"
            "- Copy short exact substrings into quote_in_source and quote_in_reference "
            "(leave quote_in_reference empty when status is neutral).\n\n"
            f"SOURCE:\n{source_text}\n\n"
            f"REFERENCE:\n{reference_text}\n\n"
            f"CLAIMS TO VERIFY:\n{json.dumps(claims, ensure_ascii=False)}"
        )

        raw = self._generate_structured(judge_prompt, VerificationReport)
        return VerificationReport.model_validate_json(raw).verdicts

    def _attach_spans(
        self,
        verdicts: list[ClaimVerdict],
        direction: str,
        source_text: str,
        reference_text: str,
    ) -> list[dict[str, Any]]:
        enriched: list[dict[str, Any]] = []
        for verdict in verdicts:
            item = verdict.model_dump()
            enriched.append(
                {
                    "direction": direction,
                    **item,
                    "source_span": _find_span(source_text, item["quote_in_source"]),
                    "reference_span": _find_span(reference_text, item["quote_in_reference"]),
                }
            )
        return enriched

    def _score_and_format_stage2(
        self,
        a_in_b: list[ClaimVerdict],
        b_in_a: list[ClaimVerdict],
        resp_a: str,
        resp_b: str,
        cos_sim: float,
        nli: dict[str, dict[str, float]],
        strict_contradiction_gate: bool = True,
        minor_diff_weight: float = 0.5,
    ) -> dict[str, Any]:
        if not 0.0 <= minor_diff_weight <= 1.0:
            raise ValueError("minor_diff_weight must be between 0.0 and 1.0.")

        score_a = sum(
            1.0
            if v.status == "supported"
            else (minor_diff_weight if v.status == "minor_diff" else 0.0)
            for v in a_in_b
        )
        score_b = sum(
            1.0
            if v.status == "supported"
            else (minor_diff_weight if v.status == "minor_diff" else 0.0)
            for v in b_in_a
        )

        recall_a = score_a / len(a_in_b) if a_in_b else 1.0
        recall_b = score_b / len(b_in_a) if b_in_a else 1.0
        f1 = (
            (2 * recall_a * recall_b) / (recall_a + recall_b)
            if (recall_a + recall_b) > 0
            else 0.0
        )

        tagged = self._attach_spans(a_in_b, "A->B", resp_a, resp_b) + self._attach_spans(
            b_in_a, "B->A", resp_b, resp_a
        )

        similar = [item for item in tagged if item["status"] == "supported"]
        minor_diff = [item for item in tagged if item["status"] == "minor_diff"]
        neutral = [item for item in tagged if item["status"] == "neutral"]
        contradicting = [item for item in tagged if item["status"] == "contradicted"]

        total = len(tagged)
        if total == 0:
            percentages = {
                "similar_pct": 100.0,
                "minor_diff_pct": 0.0,
                "neutral_pct": 0.0,
                "contradicting_pct": 0.0,
            }
        else:
            percentages = {
                "similar_pct": round((len(similar) / total) * 100, 1),
                "minor_diff_pct": round((len(minor_diff) / total) * 100, 1),
                "neutral_pct": round((len(neutral) / total) * 100, 1),
                "contradicting_pct": round((len(contradicting) / total) * 100, 1),
            }

        has_contradiction = len(contradicting) > 0
        final_score = (
            0.0 if (has_contradiction and strict_contradiction_gate) else round(f1, 4)
        )

        return {
            "stage_stopped": "Stage 2 (LLM-as-a-Judge Atomic Claims)",
            "cosine_similarity": round(cos_sim, 4),
            "nli": nli,
            "similarity": final_score,
            "similarity_percent": round(f1 * 100, 1),
            "details": {
                "f1_similarity": round(f1, 4),
                "minor_diff_weight": minor_diff_weight,
                "recall_a": round(recall_a, 4),
                "recall_b": round(recall_b, 4),
                "has_contradiction": has_contradiction,
                "breakdown": {
                    "counts": {
                        "similar": len(similar),
                        "minor_diff": len(minor_diff),
                        "neutral": len(neutral),
                        "contradicting": len(contradicting),
                        "total_checks": total,
                    },
                    "percentages": percentages,
                },
                "similar": similar,
                "minor_diff": minor_diff,
                "neutral": neutral,
                "contradicting": contradicting,
            },
        }

    def evaluate(
        self,
        resp_a: str,
        resp_b: str,
        user_prompt: str | None = None,
        low_sim_threshold: float = 0.50,
        high_entailment_threshold: float = 0.90,
        strict_contradiction_gate: bool = True,
        minor_diff_weight: float = 0.5,
        force_stage2: bool = False,
    ) -> dict[str, Any]:
        # Stage 0: Exact normalized match
        if not force_stage2 and _normalize_text(resp_a) == _normalize_text(resp_b):
            return {
                "stage_stopped": "Stage 0 (Exact Match)",
                "similarity": 1.0,
                "similarity_percent": 100.0,
            }

        # Stage 1A: Fast Bi-Encoder semantic topic filter
        cos_sim = self._cosine_similarity(resp_a, resp_b)
        if not force_stage2 and cos_sim < low_sim_threshold:
            return {
                "stage_stopped": "Stage 1A (Semantic Filter - Unrelated)",
                "cosine_similarity": round(cos_sim, 4),
                "similarity": 0.0,
                "similarity_percent": 0.0,
            }

        # Stage 1B: Bidirectional Cross-Encoder NLI check
        nli_ab = self._nli_scores(resp_a, resp_b)
        nli_ba = self._nli_scores(resp_b, resp_a)
        nli = {"a_to_b": nli_ab, "b_to_a": nli_ba}

        if (
            not force_stage2
            and nli_ab["entailment"] >= high_entailment_threshold
            and nli_ba["entailment"] >= high_entailment_threshold
        ):
            return {
                "stage_stopped": "Stage 1B (NLI Filter - Paraphrased Equivalent)",
                "cosine_similarity": round(cos_sim, 4),
                "nli": nli,
                "similarity": 1.0,
                "similarity_percent": 100.0,
            }

        # Stage 2: Atomic claim extraction & bidirectional verification
        claims_a = self._extract_claims(resp_a, user_prompt=user_prompt)
        claims_b = self._extract_claims(resp_b, user_prompt=user_prompt)

        a_in_b = self._verify_claims_against_text(
            claims_a, resp_a, resp_b, user_prompt=user_prompt
        )
        b_in_a = self._verify_claims_against_text(
            claims_b, resp_b, resp_a, user_prompt=user_prompt
        )

        return self._score_and_format_stage2(
            a_in_b=a_in_b,
            b_in_a=b_in_a,
            resp_a=resp_a,
            resp_b=resp_b,
            cos_sim=cos_sim,
            nli=nli,
            strict_contradiction_gate=strict_contradiction_gate,
            minor_diff_weight=minor_diff_weight,
        )


if __name__ == "__main__":
    evaluator = HybridSimilarityEvaluator(judge_model="gemini-3.5-flash-lite")

    print("\n--- Case 1: Unrelated ---")
    res1 = evaluator.evaluate(
        "Use docker compose up -d to start PostgreSQL on port 5432.",
        "Boil water for 8 minutes before adding pasta.",
    )
    print(json.dumps(res1, indent=2))

    print("\n--- Case 2: Paraphrase ---")
    res2 = evaluator.evaluate(
        "Start PostgreSQL in detached mode using docker compose up -d.",
        "Run docker compose up -d to launch PostgreSQL in the background.",
    )
    print(json.dumps(res2, indent=2))

    print("\n--- Case 3: Mixed (Similar + Minor Diff + Neutral + Contradicting) ---")
    res3 = evaluator.evaluate(
        resp_a=(
            "PostgreSQL 17 runs in Docker. Start the database with docker compose up -d. "
            "It exposes port 5432 and persists data in a named volume."
        ),
        resp_b=(
            "PostgreSQL 17 runs inside Docker. Boot the container using docker compose up. "
            "Note that port 5432 is closed by default and caching is handled by Redis."
        ),
        user_prompt="How do I run the database container for this project?",
    )
    print(json.dumps(res3, indent=2))