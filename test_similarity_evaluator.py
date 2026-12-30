import json
from types import SimpleNamespace

from similarity_evaluator import (
    ClaimList,
    ClaimVerdict,
    HybridSimilarityEvaluator,
    VerificationReport,
)


class FakeBiEncoder:
    def __init__(self, similarity_score: float):
        self.similarity_score = similarity_score

    def encode(self, texts, normalize_embeddings=True):
        # Returns two unit vectors whose dot product equals self.similarity_score
        s = max(-1.0, min(1.0, self.similarity_score))
        y = (1.0 - s * s) ** 0.5
        return [[1.0, 0.0], [s, y]]


class FakeNLIModel:
    def __init__(self, ab_probs, ba_probs):
        # Order matches id2label: 0=contradiction, 1=entailment, 2=neutral
        self.ab_probs = ab_probs
        self.ba_probs = ba_probs
        self.calls = 0
        self.model = SimpleNamespace(
            config=SimpleNamespace(
                id2label={0: "contradiction", 1: "entailment", 2: "neutral"}
            )
        )

    def predict(self, pairs, apply_softmax=True):
        self.calls += 1
        return [self.ab_probs if self.calls == 1 else self.ba_probs]


class FakeGeminiClient:
    def __init__(self, responses: list[str]):
        self.responses = list(responses)
        self.prompts_seen: list[str] = []
        self.models = SimpleNamespace(generate_content=self._generate_content)

    def _generate_content(self, model, contents, config):
        self.prompts_seen.append(contents)
        return SimpleNamespace(text=self.responses.pop(0))


def _make_evaluator(
    cos_sim=0.85,
    ab_probs=(0.05, 0.50, 0.45),
    ba_probs=(0.05, 0.50, 0.45),
    gemini_responses=None,
):
    fake_client = FakeGeminiClient(gemini_responses or [])
    evaluator = HybridSimilarityEvaluator(
        bi_encoder=FakeBiEncoder(cos_sim),
        nli_model=FakeNLIModel(ab_probs, ba_probs),
        client=fake_client,
    )
    return evaluator, fake_client


def test_stage0_exact_match():
    evaluator, client = _make_evaluator()
    result = evaluator.evaluate("Hello   World", "  hello world ")
    assert result["stage_stopped"] == "Stage 0 (Exact Match)"
    assert result["similarity"] == 1.0
    assert result["similarity_percent"] == 100.0
    assert client.prompts_seen == []


def test_stage1a_unrelated_short_circuit():
    evaluator, client = _make_evaluator(cos_sim=0.20)
    result = evaluator.evaluate("Docker setup", "Pasta recipe", low_sim_threshold=0.50)
    assert result["stage_stopped"] == "Stage 1A (Semantic Filter - Unrelated)"
    assert result["similarity"] == 0.0
    assert result["similarity_percent"] == 0.0
    assert client.prompts_seen == []


def test_stage1b_paraphrase_short_circuit():
    evaluator, client = _make_evaluator(
        cos_sim=0.88,
        ab_probs=(0.01, 0.96, 0.03),
        ba_probs=(0.01, 0.95, 0.04),
    )
    result = evaluator.evaluate("Start db in background.", "Run db detached.")
    assert result["stage_stopped"] == "Stage 1B (NLI Filter - Paraphrased Equivalent)"
    assert result["similarity"] == 1.0
    assert result["similarity_percent"] == 100.0
    assert client.prompts_seen == []


def test_stage1b_asymmetric_entailment_escalates_to_stage2():
    claims_a = ClaimList(claims=["Fact 1."]).model_dump_json()
    claims_b = ClaimList(claims=["Fact 1."]).model_dump_json()
    verdicts_ab = VerificationReport(
        verdicts=[
            ClaimVerdict(
                claim="Fact 1.",
                status="supported",
                quote_in_source="Fact 1",
                quote_in_reference="Fact 1",
                reason="Both confirm Fact 1.",
            )
        ]
    ).model_dump_json()
    verdicts_ba = verdicts_ab

    evaluator, client = _make_evaluator(
        cos_sim=0.82,
        ab_probs=(0.01, 0.97, 0.02),
        ba_probs=(0.05, 0.40, 0.55),  # Asymmetric -> must escalate
        gemini_responses=[claims_a, claims_b, verdicts_ab, verdicts_ba],
    )
    result = evaluator.evaluate("Fact 1.", "Fact 1 with extra detail.")
    assert result["stage_stopped"] == "Stage 2 (LLM-as-a-Judge Atomic Claims)"
    assert len(client.prompts_seen) == 4


def test_stage2_mixed_similar_neutral_contradicting():
    resp_a = (
        "PostgreSQL 17 runs on port 5432. "
        "Start with docker compose up -d. "
        "Data uses a named volume."
    )
    resp_b = (
        "PostgreSQL 17 listens on port 5432. "
        "Start with docker compose up. "
        "Caching uses Redis."
    )

    claims_a = ClaimList(
        claims=[
            "PostgreSQL 17 runs on port 5432.",
            "Start with docker compose up -d.",
            "Data uses a named volume.",
        ]
    ).model_dump_json()
    claims_b = ClaimList(
        claims=[
            "PostgreSQL 17 listens on port 5432.",
            "Start with docker compose up.",
            "Caching uses Redis.",
        ]
    ).model_dump_json()
    verdicts_ab = VerificationReport(
        verdicts=[
            ClaimVerdict(
                claim="PostgreSQL 17 runs on port 5432.",
                status="supported",
                quote_in_source="PostgreSQL 17 runs on port 5432",
                quote_in_reference="PostgreSQL 17 listens on port 5432",
                reason="Both confirm PostgreSQL 17 on port 5432.",
            ),
            ClaimVerdict(
                claim="Start with docker compose up -d.",
                status="contradicted",
                quote_in_source="docker compose up -d",
                quote_in_reference="docker compose up",
                reason="Reference omits the detached -d flag.",
            ),
            ClaimVerdict(
                claim="Data uses a named volume.",
                status="neutral",
                quote_in_source="Data uses a named volume",
                quote_in_reference="",
                reason="Reference does not mention storage volumes.",
            ),
        ]
    ).model_dump_json()
    verdicts_ba = VerificationReport(
        verdicts=[
            ClaimVerdict(
                claim="PostgreSQL 17 listens on port 5432.",
                status="supported",
                quote_in_source="PostgreSQL 17 listens on port 5432",
                quote_in_reference="PostgreSQL 17 runs on port 5432",
                reason="Both confirm PostgreSQL 17 on port 5432.",
            ),
            ClaimVerdict(
                claim="Start with docker compose up.",
                status="contradicted",
                quote_in_source="docker compose up",
                quote_in_reference="docker compose up -d",
                reason="Reference specifies the detached -d flag.",
            ),
            ClaimVerdict(
                claim="Caching uses Redis.",
                status="neutral",
                quote_in_source="Caching uses Redis",
                quote_in_reference="",
                reason="Reference does not mention caching.",
            ),
        ]
    ).model_dump_json()

    user_prompt = "How do I start the database container?"
    evaluator, client = _make_evaluator(
        cos_sim=0.84,
        ab_probs=(0.85, 0.05, 0.10),
        ba_probs=(0.88, 0.04, 0.08),
        gemini_responses=[claims_a, claims_b, verdicts_ab, verdicts_ba],
    )
    result = evaluator.evaluate(
        resp_a,
        resp_b,
        user_prompt=user_prompt,
        force_stage2=True,
    )

    assert result["similarity"] == 0.0
    assert result["similarity_percent"] == 33.3
    assert result["details"]["f1_similarity"] == 0.3333
    assert result["details"]["has_contradiction"] is True
    assert result["details"]["breakdown"]["counts"] == {
        "similar": 2,
        "minor_diff": 0,
        "neutral": 2,
        "contradicting": 2,
        "total_checks": 6,
    }
    assert result["details"]["breakdown"]["percentages"] == {
        "similar_pct": 33.3,
        "minor_diff_pct": 0.0,
        "neutral_pct": 33.3,
        "contradicting_pct": 33.3,
    }

    contradiction = result["details"]["contradicting"][0]
    span = contradiction["source_span"]
    assert span is not None
    assert resp_a[span["start"] : span["end"]] == "docker compose up -d"
    assert all(user_prompt in p for p in client.prompts_seen)


def test_stage2_minor_diff_does_not_trigger_contradiction_gate():
    resp_a = "ANDREW is of average height."
    resp_b = "ANDREW is medium-tall."

    claims_a = ClaimList(claims=["ANDREW is of average height."]).model_dump_json()
    claims_b = ClaimList(claims=["ANDREW is medium-tall."]).model_dump_json()
    verdicts_ab = VerificationReport(
        verdicts=[
            ClaimVerdict(
                claim="ANDREW is of average height.",
                status="minor_diff",
                quote_in_source="average height",
                quote_in_reference="medium-tall",
                reason="Adjacent height descriptors rather than direct opposites.",
            )
        ]
    ).model_dump_json()
    verdicts_ba = VerificationReport(
        verdicts=[
            ClaimVerdict(
                claim="ANDREW is medium-tall.",
                status="minor_diff",
                quote_in_source="medium-tall",
                quote_in_reference="average height",
                reason="Adjacent height descriptors rather than direct opposites.",
            )
        ]
    ).model_dump_json()

    evaluator, _ = _make_evaluator(
        cos_sim=0.86,
        ab_probs=(0.20, 0.30, 0.50),
        ba_probs=(0.20, 0.30, 0.50),
        gemini_responses=[claims_a, claims_b, verdicts_ab, verdicts_ba],
    )
    result = evaluator.evaluate(resp_a, resp_b, force_stage2=True)

    assert result["details"]["has_contradiction"] is False
    assert result["similarity"] == 0.5
    assert result["similarity_percent"] == 50.0
    assert result["details"]["breakdown"]["counts"] == {
        "similar": 0,
        "minor_diff": 2,
        "neutral": 0,
        "contradicting": 0,
        "total_checks": 2,
    }
    assert result["details"]["breakdown"]["percentages"] == {
        "similar_pct": 0.0,
        "minor_diff_pct": 100.0,
        "neutral_pct": 0.0,
        "contradicting_pct": 0.0,
    }
    span = result["details"]["minor_diff"][0]["source_span"]
    assert span is not None
    assert resp_a[span["start"] : span["end"]] == "average height"


def test_stage2_non_strict_gate_returns_f1():
    claims_a = ClaimList(claims=["A", "B"]).model_dump_json()
    claims_b = ClaimList(claims=["A", "C"]).model_dump_json()
    verdicts_ab = VerificationReport(
        verdicts=[
            ClaimVerdict(
                claim="A",
                status="supported",
                quote_in_source="A",
                quote_in_reference="A",
                reason="Match",
            ),
            ClaimVerdict(
                claim="B",
                status="contradicted",
                quote_in_source="B",
                quote_in_reference="C",
                reason="Conflict",
            ),
        ]
    ).model_dump_json()
    verdicts_ba = VerificationReport(
        verdicts=[
            ClaimVerdict(
                claim="A",
                status="supported",
                quote_in_source="A",
                quote_in_reference="A",
                reason="Match",
            ),
            ClaimVerdict(
                claim="C",
                status="contradicted",
                quote_in_source="C",
                quote_in_reference="B",
                reason="Conflict",
            ),
        ]
    ).model_dump_json()

    evaluator, _ = _make_evaluator(
        cos_sim=0.80,
        ab_probs=(0.90, 0.05, 0.05),
        ba_probs=(0.90, 0.05, 0.05),
        gemini_responses=[claims_a, claims_b, verdicts_ab, verdicts_ba],
    )
    result = evaluator.evaluate(
        "A B", "A C", strict_contradiction_gate=False, force_stage2=True
    )
    assert result["similarity"] == 0.5
    assert result["similarity_percent"] == 50.0
    assert result["details"]["has_contradiction"] is True


def test_stage2_partial_neutral_only():
    claims_a = ClaimList(claims=["Shared fact", "Extra detail"]).model_dump_json()
    claims_b = ClaimList(claims=["Shared fact"]).model_dump_json()
    verdicts_ab = VerificationReport(
        verdicts=[
            ClaimVerdict(
                claim="Shared fact",
                status="supported",
                quote_in_source="Shared fact",
                quote_in_reference="Shared fact",
                reason="Match",
            ),
            ClaimVerdict(
                claim="Extra detail",
                status="neutral",
                quote_in_source="Extra detail",
                quote_in_reference="",
                reason="Only in A",
            ),
        ]
    ).model_dump_json()
    verdicts_ba = VerificationReport(
        verdicts=[
            ClaimVerdict(
                claim="Shared fact",
                status="supported",
                quote_in_source="Shared fact",
                quote_in_reference="Shared fact",
                reason="Match",
            ),
        ]
    ).model_dump_json()

    evaluator, _ = _make_evaluator(
        cos_sim=0.86,
        ab_probs=(0.01, 0.60, 0.39),
        ba_probs=(0.01, 0.80, 0.19),
        gemini_responses=[claims_a, claims_b, verdicts_ab, verdicts_ba],
    )
    result = evaluator.evaluate(
        "Shared fact. Extra detail.", "Shared fact.", force_stage2=True
    )
    assert result["details"]["has_contradiction"] is False
    assert result["similarity"] == 0.6667
    assert result["similarity_percent"] == 66.7
    assert result["details"]["breakdown"]["percentages"] == {
        "similar_pct": 66.7,
        "minor_diff_pct": 0.0,
        "neutral_pct": 33.3,
        "contradicting_pct": 0.0,
    }


def test_stage2_empty_claims():
    empty_claims = json.dumps({"claims": []})
    evaluator, client = _make_evaluator(
        gemini_responses=[empty_claims, empty_claims]
    )
    result = evaluator.evaluate("Hi!", "Hello!", force_stage2=True)
    assert result["similarity"] == 1.0
    assert result["similarity_percent"] == 100.0
    assert result["details"]["breakdown"]["counts"]["total_checks"] == 0
    # Only extraction calls run; empty claims skip verification calls
    assert len(client.prompts_seen) == 2