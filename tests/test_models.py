import json

import httpx
import pytest

from src.analyzer import Analyzer
from src.classic_model import ClassicModel, extract_aspects
from src.llm_model import ChatCompletions, Completion, LLMModel, restore_evidence_letter, retry_after_seconds
from src.preprocess import detect_language, normalize
from src.schemas import AnalyzeRequest


@pytest.fixture(scope="module")
def classic():
    return ClassicModel()


@pytest.mark.parametrize(
    ("text", "lang"),
    [
        ("Məhsul əladır, amma çatdırılma gecikdi.", "az"),
        ("Great product, but delivery was late.", "en"),
        ("Товар хороший, но доставка задержалась.", "ru"),
    ],
)
def test_classic_mixed_aspects(classic, text, lang):
    result, usage = Analyzer(classic, LLMModel(None)).analyze(AnalyzeRequest(text=text))
    assert result.lang == lang
    assert result.overall == "mixed"
    assert {(a.aspect, a.sentiment) for a in result.aspects} == {("quality", "positive"), ("delivery", "negative")}
    assert all(a.evidence in text for a in result.aspects)
    assert usage.attempts == 0


def test_normalization_and_language_override(classic):
    assert normalize("  Ə  İ I  Ğ Ş Ç Ö Ü Ё Ж ") == "ə i ı ğ ş ç ö ü ё ж"
    assert detect_language("OK") is None
    analyzer = Analyzer(classic, LLMModel(None))
    unknown, _ = analyzer.analyze(AnalyzeRequest(text="OK"))
    assert unknown.lang is None and unknown.uncertain_reason == "language_undetermined"
    explicit, _ = analyzer.analyze(AnalyzeRequest(text="OK", lang="en"))
    assert explicit.lang == "en" and explicit.overall is not None


def test_local_aspect_negation_and_sarcasm():
    aspects, flag = extract_aspects("The courier was not quick.", "en")
    assert not flag and aspects[0].sentiment == "negative"
    aspects, flag = extract_aspects("Excellent delivery, only six weeks behind schedule!", "en")
    assert flag and aspects[0].sentiment == "negative"
    assert aspects[0].evidence == "Excellent delivery, only six weeks behind schedule!"


def test_http_retry_usage_and_low_confidence(classic):
    sent_messages = []

    def handler(request):
        body = json.loads(request.content)
        assert request.url.path == "/v1/chat/completions"
        assert body["response_format"] == {"type": "json_object"}
        assert json.loads(body["messages"][-1]["content"])["review"] == "Good product"
        sent_messages.append(body["messages"])
        quote = "copied incorrectly" if len(sent_messages) == 1 else "Good product"
        return httpx.Response(200, json={
            "choices": [{"message": {"content": json.dumps({
                "overall": "positive", "confidence": 0.34,
                "aspects": [{"aspect": "quality", "sentiment": "positive", "evidence": quote}],
            })}}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 9},
        })

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        llm = LLMModel(ChatCompletions(client, "https://provider.test/v1", "fixture", ""))
        review, usage = Analyzer(classic, llm).analyze(AnalyzeRequest(text="Good product", model="llm"))
    assert len(sent_messages) == usage.attempts == usage.reported_attempts == 2
    assert usage.input_tokens == 24 and usage.output_tokens == 18
    assert review.uncertain_reason == "low_confidence" and review.overall == "positive"


@pytest.mark.parametrize("content", [None, "not JSON", '{"confidence": 1, "confidence": 0}'])
def test_invalid_model_output_stops_after_one_retry(classic, content):
    llm = LLMModel(lambda _: Completion(content, None))
    review, usage = Analyzer(classic, llm).analyze(AnalyzeRequest(text="Good product", model="llm"))
    assert review.uncertain_reason == "invalid_model_output"
    assert review.overall is None and review.confidence is None and not review.aspects
    assert usage.attempts == 2 and usage.reported_attempts == 0


def test_provider_error_stops_without_retry(classic):
    with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(401))) as client:
        llm = LLMModel(ChatCompletions(client, "https://provider.test/v1", "fixture", ""))
        review, usage = Analyzer(classic, llm).analyze(AnalyzeRequest(text="Good product", model="llm"))
    assert review.uncertain_reason == "provider_error"
    assert usage.attempts == 1 and usage.reported_attempts == 0


def test_429_honors_retry_after_and_keeps_usage(classic, monkeypatch):
    waits = []
    monkeypatch.setattr("src.llm_model.sleep", waits.append)
    replies = iter([
        httpx.Response(429, headers={"Retry-After": "3"}),
        httpx.Response(200, json={
            "choices": [{"message": {"content": '{"overall":"positive","aspects":[],"confidence":0.9}'}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 8},
        }),
    ])
    with httpx.Client(transport=httpx.MockTransport(lambda _: next(replies))) as client:
        llm = LLMModel(ChatCompletions(client, "https://provider.test/v1", "fixture", ""))
        review, usage = Analyzer(classic, llm).analyze(AnalyzeRequest(text="Good product", model="llm"))
    assert review.overall == "positive"
    assert waits == [3]
    assert usage.attempts == 2 and usage.reported_attempts == usage.rate_limited_attempts == 1
    assert usage.input_tokens == 20 and usage.output_tokens == 8


@pytest.mark.parametrize(("header", "waits", "attempts"), [(None, [2, 4], 3), ("900", [], 1)])
def test_429_retry_budget_exhaustion(classic, monkeypatch, header, waits, attempts):
    slept = []
    monkeypatch.setattr("src.llm_model.sleep", slept.append)
    headers = {"Retry-After": header} if header else {}
    with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(429, headers=headers))) as client:
        llm = LLMModel(ChatCompletions(client, "https://provider.test/v1", "fixture", ""))
        review, usage = Analyzer(classic, llm).analyze(AnalyzeRequest(text="Good product", model="llm"))
    assert review.overall is None and review.uncertain_reason == "rate_limited"
    assert slept == waits
    assert usage.attempts == usage.rate_limited_attempts == attempts


def test_retry_after_supports_http_dates():
    assert retry_after_seconds("Wed, 21 Oct 2015 07:28:00 GMT") == 0
    assert retry_after_seconds("invalid") is None


def test_evidence_repair_only_restores_a_unique_dropped_letter():
    quote = "Bu bağlamanın ölçüsünü göstərilər."
    source = "Bu bağlamanın ölçüsünü göstərirlər."
    assert restore_evidence_letter(quote, source) == source
    assert restore_evidence_letter(quote, source + " Bu bağlamanın ölçüsünü göstərilşər.") == quote
    assert restore_evidence_letter("unrelated wording that never appeared", source) == "unrelated wording that never appeared"
