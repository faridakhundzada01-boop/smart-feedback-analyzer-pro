import pytest
from pydantic import ValidationError

from src.schemas import AnalyzeRequest, AnalyzeResponse, ModelPrediction


@pytest.mark.parametrize("lang", ["auto", "az", "en", "ru"])
def test_request_preserves_text(lang):
    assert AnalyzeRequest(text="  Məhsul  ", lang=lang).text == "  Məhsul  "


@pytest.mark.parametrize(
    "request_data",
    [
        {"text": " \n "},
        {"text": 1},
        {"text": "x" * 4001},
        {"text": "hello", "lang": "fr"},
        {"text": "hello", "model": "other"},
        {"text": "hello", "unknown": 1},
    ],
)
def test_bad_request(request_data):
    with pytest.raises(ValidationError):
        AnalyzeRequest.model_validate(request_data)


@pytest.mark.parametrize("score", ["0.7", -0.1, 1.1, float("nan"), float("inf"), True])
def test_confidence_is_finite_and_numeric(score):
    with pytest.raises(ValidationError):
        ModelPrediction(overall="neutral", aspects=[], confidence=score)


def test_aspect_uniqueness():
    aspect = {"aspect": "price", "sentiment": "neutral", "evidence": "price"}
    with pytest.raises(ValidationError, match="unique"):
        ModelPrediction(overall="neutral", aspects=[aspect, aspect], confidence=0.7)


def test_response_evidence_matches_original():
    with pytest.raises(ValidationError, match="verbatim"):
        AnalyzeResponse(
            text="Poor service", lang="en", overall="negative", confidence=0.8,
            aspects=[{"aspect": "service", "sentiment": "negative", "evidence": "poor service"}],
            model="llm", uncertain=False, uncertain_reason=None, latency_ms=1.0,
        )


def test_failed_response_cannot_claim_neutral():
    with pytest.raises(ValidationError, match="failed analysis"):
        AnalyzeResponse(
            text="Good", lang="en", overall="neutral", confidence=None, aspects=[],
            model="llm", uncertain=True, uncertain_reason="provider_error", latency_ms=1.0,
        )
