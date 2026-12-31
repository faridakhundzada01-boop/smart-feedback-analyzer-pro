import os
from time import perf_counter

from .classic_model import ClassicModel
from .llm_model import LLMModel, TokenUsage
from .preprocess import detect_language
from .schemas import AnalyzeRequest, AnalyzeResponse

# Classic uses the development cutoff. The LLM default is provisional until a live dev run.
DEFAULT_THRESHOLDS = {"classic": 0.2841, "llm": 0.65}


def configured_thresholds() -> dict[str, float]:
    thresholds = {}
    for name, default in DEFAULT_THRESHOLDS.items():
        key = f"{name.upper()}_CONFIDENCE_THRESHOLD"
        value = float(os.getenv(key, "") or default)
        if not 0 <= value <= 1:
            raise ValueError(f"{key} must be a number between 0 and 1")
        thresholds[name] = value
    return thresholds


class Analyzer:
    def __init__(self, classic: ClassicModel, llm: LLMModel, thresholds: dict[str, float] | None = None):
        self.classic = classic
        self.llm = llm
        self.thresholds = DEFAULT_THRESHOLDS | (thresholds or {})

    def analyze(self, request: AnalyzeRequest) -> tuple[AnalyzeResponse, TokenUsage]:
        start = perf_counter()
        lang = detect_language(request.text) if request.lang == "auto" else request.lang
        usage = TokenUsage()
        prediction = None
        reason = None
        if lang is None:
            reason = "language_undetermined"
        elif request.model == "classic":
            prediction = self.classic.predict(request.text, lang)
        else:
            prediction, reason, usage = self.llm.predict(request.text, lang)
        if prediction is not None and prediction.confidence < self.thresholds[request.model]:
            reason = "low_confidence"
        return AnalyzeResponse(
            text=request.text,
            lang=lang,
            overall=prediction.overall if prediction else None,
            aspects=prediction.aspects if prediction else [],
            confidence=prediction.confidence if prediction else None,
            uncertain=reason is not None,
            uncertain_reason=reason,
            model=request.model,
            latency_ms=(perf_counter() - start) * 1000,
        ), usage
