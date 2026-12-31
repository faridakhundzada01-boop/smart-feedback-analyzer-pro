from typing import Annotated, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, AfterValidator, model_validator

Language = Literal["az", "en", "ru"]
LanguageChoice = Literal["auto", "az", "en", "ru"]
Sentiment = Literal["positive", "neutral", "negative", "mixed"]
Aspect = Literal["price", "quality", "delivery", "service"]
ModelName = Literal["classic", "llm"]
Failure = Literal[
    "language_undetermined", "invalid_model_output", "provider_error", "provider_unconfigured", "rate_limited"
]
UncertainReason = Literal[
    "low_confidence", "language_undetermined", "invalid_model_output", "provider_error",
    "provider_unconfigured", "rate_limited"
]
LANGUAGES = get_args(Language)
SENTIMENTS = get_args(Sentiment)
ASPECTS = get_args(Aspect)


def nonblank(value: str) -> str:
    if not value.strip():
        raise ValueError("must contain non-whitespace characters")
    return value


ReviewText = Annotated[str, Field(min_length=1, max_length=4000), AfterValidator(nonblank)]
Evidence = Annotated[str, Field(min_length=1, max_length=160), AfterValidator(nonblank)]
Confidence = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


class StrictModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class AnalyzeRequest(StrictModel):
    text: ReviewText
    lang: LanguageChoice = "auto"
    model: ModelName = "classic"


class AspectResult(StrictModel):
    aspect: Aspect
    sentiment: Sentiment
    evidence: Evidence


def validate_aspects(aspects: list[AspectResult], text: str | None = None) -> None:
    if len({item.aspect for item in aspects}) != len(aspects):
        raise ValueError("aspect names must be unique")
    if text is not None and any(item.evidence not in text for item in aspects):
        raise ValueError("aspect evidence must be a verbatim excerpt from the review")


class ModelPrediction(StrictModel):
    overall: Sentiment
    aspects: Annotated[list[AspectResult], Field(max_length=4)]
    confidence: Confidence

    @model_validator(mode="after")
    def unique_aspects(self):
        validate_aspects(self.aspects)
        return self


class AnalyzeResponse(StrictModel):
    text: ReviewText
    lang: Language | None
    overall: Sentiment | None
    aspects: Annotated[list[AspectResult], Field(max_length=4)]
    confidence: Confidence | None
    uncertain: bool
    uncertain_reason: UncertainReason | None
    model: ModelName
    latency_ms: Annotated[float, Field(ge=0, allow_inf_nan=False)]

    @model_validator(mode="after")
    def consistent_response(self):
        validate_aspects(self.aspects, self.text)
        reason = self.uncertain_reason
        if self.uncertain != (reason is not None):
            raise ValueError("uncertain must agree with uncertain_reason")
        if (self.lang is None) != (reason == "language_undetermined"):
            raise ValueError("a missing language requires language_undetermined")
        if reason in (None, "low_confidence"):
            if self.overall is None or self.confidence is None:
                raise ValueError("successful analysis requires sentiment and confidence")
        elif self.overall is not None or self.confidence is not None or self.aspects:
            raise ValueError("failed analysis cannot contain a prediction")
        return self
