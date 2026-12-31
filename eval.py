"""Compare feedback models on development reviews or a frozen manual test set."""

import argparse
import csv
import json
import math
import os
from collections import Counter
from pathlib import Path
from statistics import median
from time import sleep

import httpx
import numpy as np
from dotenv import load_dotenv
from sklearn.metrics import confusion_matrix, f1_score

from src.analyzer import Analyzer, configured_thresholds
from src.classic_model import ROOT, ClassicModel
from src.llm_model import LLMModel
from src.preprocess import detect_language, normalize
from src.schemas import ASPECTS, LANGUAGES, SENTIMENTS, AnalyzeRequest

MODELS = ("classic", "llm")
ABSENT = "absent"
UNCERTAIN = "uncertain"
MISSING = "missing"


def read_reviews(path: Path) -> list[dict]:
    fields = {"id", "text", "lang", "overall", *ASPECTS}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not fields <= set(reader.fieldnames or ()):
            raise ValueError(f"{path.name} needs columns: {', '.join(sorted(fields))}")
        rows = []
        seen_ids = set()
        seen_texts = set()
        for number, row in enumerate(reader, start=2):
            if None in row or any(row[key] is None for key in fields):
                raise ValueError(f"{path.name}:{number} has the wrong number of cells")
            identifier = row["id"].strip()
            lang = row["lang"].strip()
            overall = row["overall"].strip()
            text = row["text"]
            if not text.strip() or not overall:
                raise ValueError(f"{path.name}:{number} needs review text and a manual overall label")
            if lang not in LANGUAGES or overall not in SENTIMENTS:
                raise ValueError(f"{path.name}:{number} has an invalid language or overall label")
            AnalyzeRequest(text=text, lang=lang)
            if not identifier or identifier in seen_ids or normalize(text) in seen_texts:
                raise ValueError(f"{path.name}:{number} has a missing ID or a duplicate review or ID")
            aspects = {aspect: row[aspect].strip() for aspect in ASPECTS if row[aspect].strip()}
            if any(label not in SENTIMENTS for label in aspects.values()):
                raise ValueError(f"{path.name}:{number} has an invalid aspect label")
            seen_ids.add(identifier)
            seen_texts.add(normalize(text))
            rows.append({"id": identifier, "text": text, "lang": lang, "overall": overall, "aspects": aspects})
    if not rows:
        raise ValueError(f"{path.name} has no reviews")
    return rows


def check_holdout(rows: list[dict], comparison_paths: list[Path]) -> None:
    if len(rows) < 60:
        raise ValueError("Final evaluation requires at least 60 manually labeled reviews.")
    if {row["lang"] for row in rows} != set(LANGUAGES):
        raise ValueError("Final evaluation requires reviews in az, en, and ru.")
    held_out = {normalize(row["text"]): row["id"] for row in rows}
    for path in comparison_paths:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                if normalize(row["text"]) in held_out:
                    identifier = held_out[normalize(row["text"])]
                    raise ValueError(f"Test review {identifier} also appears in {path.name}.")


def score_sentiment(gold: list[str], predicted: list[str]) -> float:
    return float(f1_score(gold, predicted, labels=list(SENTIMENTS), average="macro", zero_division=0))


def score_rows(rows: list[dict]) -> dict:
    gold = [row["gold_overall"] for row in rows]
    raw = [row["predicted_overall"] or MISSING for row in rows]
    decision = [
        MISSING if row["predicted_overall"] is None
        else UNCERTAIN if row["uncertain"] else row["predicted_overall"]
        for row in rows
    ]
    columns = [*SENTIMENTS, UNCERTAIN, MISSING]
    matrix = confusion_matrix(gold, decision, labels=columns)[:len(SENTIMENTS)].tolist()
    accepted = [(actual, guess) for actual, guess in zip(gold, decision) if guess in SENTIMENTS]
    gold_aspects = [row["gold_aspects"].get(aspect, ABSENT) for row in rows for aspect in ASPECTS]
    aspect_maps = [{item["aspect"]: item["sentiment"] for item in row["predicted_aspects"]} for row in rows]
    predicted_aspects = [labels.get(aspect, ABSENT) for labels in aspect_maps for aspect in ASPECTS]
    gold_presence = [label != ABSENT for label in gold_aspects]
    predicted_presence = [label != ABSENT for label in predicted_aspects]
    matched = [(actual, guess) for actual, guess in zip(gold_aspects, predicted_aspects) if ABSENT not in (actual, guess)]
    latencies = [row["latency_ms"] for row in rows]
    return {
        "n": len(rows),
        "gold_label_counts": {label: gold.count(label) for label in SENTIMENTS},
        "macro_f1": score_sentiment(gold, decision),
        "raw_macro_f1": score_sentiment(gold, raw),
        "overall_accuracy": sum(actual == guess for actual, guess in zip(gold, decision)) / len(rows),
        "raw_accuracy": sum(actual == guess for actual, guess in zip(gold, raw)) / len(rows),
        "confusion_matrix": {"gold_rows": list(SENTIMENTS), "prediction_columns": columns, "counts": matrix},
        "coverage": len(accepted) / len(rows),
        "accepted_accuracy": sum(actual == guess for actual, guess in accepted) / len(accepted) if accepted else None,
        "uncertainty_reasons": dict(Counter(row["uncertain_reason"] for row in rows if row["uncertain_reason"])),
        "aspect_detection_f1": float(f1_score(gold_presence, predicted_presence, zero_division=0)),
        "aspect_sentiment_macro_f1": score_sentiment(gold_aspects, predicted_aspects),
        "matched_aspect_sentiment_accuracy": sum(a == b for a, b in matched) / len(matched) if matched else None,
        "gold_aspect_mentions": sum(gold_presence),
        "predicted_aspect_mentions": sum(predicted_presence),
        "median_latency_ms": median(latencies),
        "p95_latency_ms": float(np.percentile(latencies, 95)),
    }


def money_rate(prefix: str) -> float | None:
    """Read one USD rate and normalize it to dollars per million tokens."""
    values = [
        (f"{prefix}_{suffix}", os.getenv(f"{prefix}_{suffix}", "").strip(), scale)
        for suffix, scale in (("PER_MILLION", 1), ("PER_1K", 1000))
    ]
    supplied = [(name, value, scale) for name, value, scale in values if value]
    if not supplied:
        return None
    if len(supplied) != 1:
        raise ValueError(f"Set only one rate unit for {prefix}.")
    name, raw, scale = supplied[0]
    try:
        amount = float(raw) * scale
    except ValueError:
        raise ValueError(f"{name} must be a finite, non-negative USD rate") from None
    if not math.isfinite(amount) or amount < 0:
        raise ValueError(f"{name} must be a finite, non-negative USD rate")
    return amount


def score_cost(
    rows: list[dict], model: str,
    rates: tuple[float | None, float | None],
    paid_rates: tuple[float | None, float | None] = (None, None),
) -> dict:
    input_tokens = sum(row["input_tokens"] for row in rows)
    output_tokens = sum(row["output_tokens"] for row in rows)
    attempts = sum(row["attempts"] for row in rows)
    reported = sum(row["reported_attempts"] for row in rows)
    rejected = sum(row.get("rate_limited_attempts", 0) for row in rows)
    complete = attempts == reported + rejected

    def price(rate_pair, *, local=False):
        input_rate, output_rate = rate_pair
        observed = None
        if local or (attempts and rate_pair == (0, 0)):
            observed = 0.0
        elif reported and input_rate is not None and output_rate is not None:
            observed = (input_tokens * input_rate + output_tokens * output_rate) / 1_000_000
        known_total = local or rate_pair == (0, 0) or complete
        per_review = observed / len(rows) if observed is not None and known_total else None
        return {
            "input_usd_per_million": input_rate,
            "output_usd_per_million": output_rate,
            "observed_usage_cost_usd": observed,
            "usd_per_review": per_review,
            "usd_per_1000_reviews": None if per_review is None else per_review * 1000,
        }

    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "api_attempts": attempts,
        "attempts_with_usage": reported,
        "rate_limited_attempts": rejected,
        "billing_basis": "no_api_calls" if model == "classic" else "configured_tier_rates",
        **(price((None, None), local=True) if model == "classic" else price(rates)),
        "paid_equivalent": price(paid_rates) if model == "llm" else None,
    }


def evaluate_detection(reviews: list[dict]) -> dict:
    by_language = {}
    for lang in LANGUAGES:
        guesses = [detect_language(review["text"]) for review in reviews if review["lang"] == lang]
        if guesses:
            by_language[lang] = {
                "n": len(guesses),
                "correct": guesses.count(lang),
                "undetermined": guesses.count(None),
                "accuracy": guesses.count(lang) / len(guesses),
            }
    return {
        "accuracy": sum(item["correct"] for item in by_language.values()) / len(reviews),
        "undetermined": sum(item["undetermined"] for item in by_language.values()),
        "by_language": by_language,
    }


def recommend_threshold(rows: list[dict]) -> dict | None:
    """Find the highest confidence cutoff that retains at least 80% of development reviews."""
    candidates = {0.0, *(row["confidence"] for row in rows if row["confidence"] is not None)}
    for threshold in sorted(candidates, reverse=True):
        accepted = [row for row in rows if row["confidence"] is not None and row["confidence"] >= threshold]
        coverage = len(accepted) / len(rows)
        if coverage >= 0.80:
            accuracy = sum(row["gold_overall"] == row["predicted_overall"] for row in accepted) / len(accepted)
            return {"threshold": threshold, "coverage": coverage, "accepted_accuracy": accuracy}
    return None


def evaluate_model(analyzer: Analyzer, model: str, reviews: list[dict], delay_seconds: float = 0) -> list[dict]:
    predictions = []
    for index, review in enumerate(reviews):
        if model == "llm" and index and delay_seconds:
            sleep(delay_seconds)
        response, usage = analyzer.analyze(AnalyzeRequest(text=review["text"], lang=review["lang"], model=model))
        predictions.append({
            "id": review["id"],
            "model": model,
            "lang": review["lang"],
            "text": review["text"],
            "gold_overall": review["overall"],
            "predicted_overall": response.overall,
            "gold_aspects": review["aspects"],
            "predicted_aspects": [aspect.model_dump() for aspect in response.aspects],
            "confidence": response.confidence,
            "uncertain": response.uncertain,
            "uncertain_reason": response.uncertain_reason,
            "latency_ms": response.latency_ms,
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "attempts": usage.attempts,
            "reported_attempts": usage.reported_attempts,
            "rate_limited_attempts": usage.rate_limited_attempts,
        })
    return predictions


def write_artifacts(directory: Path, report: dict, predictions: list[dict]) -> None:
    directory.mkdir(exist_ok=True, parents=True)
    (directory / "evaluation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (directory / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["split", *predictions[0].keys()])
        writer.writeheader()
        for row in predictions:
            writer.writerow({
                **row,
                "split": report["split"],
                "gold_aspects": json.dumps(row["gold_aspects"], ensure_ascii=False),
                "predicted_aspects": json.dumps(row["predicted_aspects"], ensure_ascii=False),
            })


def nonnegative_seconds(raw: str) -> float:
    try:
        value = float(raw)
    except ValueError:
        raise argparse.ArgumentTypeError("enter a finite, non-negative number of seconds") from None
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError("enter a finite, non-negative number of seconds")
    return value


def main(argv=None):
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("test", "dev"), default="test")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--reviews", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--check-data", action="store_true", help="validate labels and overlap without calling either model")
    parser.add_argument("--delay-seconds", type=nonnegative_seconds, default=0, help="pause between LLM reviews")
    parser.add_argument(
        "--max-retry-wait-seconds", type=nonnegative_seconds, default=60,
        help="total HTTP 429 retry wait allowed per review (default: 60)",
    )
    args = parser.parse_args(argv)
    path = args.reviews or ROOT / "data" / ("test_labeled.csv" if args.split == "test" else "dev_labeled.csv")
    train_path = ROOT / "data/train_classic.csv"
    try:
        reviews = read_reviews(path)
        if args.split == "test":
            check_holdout(reviews, [train_path, ROOT / "data/dev_labeled.csv", ROOT / "data/sample_batch_500.csv"])
        if args.check_data:
            counts = Counter((row["lang"], row["overall"]) for row in reviews)
            print(f"{path.name}: {len(reviews)} labeled {args.split} reviews passed validation")
            for lang in LANGUAGES:
                print(lang, " ".join(f"{label}={counts[lang, label]}" for label in SENTIMENTS))
            return
        thresholds = configured_thresholds()
        use_llm = "llm" in args.models
        rates = (money_rate("LLM_INPUT_USD"), money_rate("LLM_OUTPUT_USD")) if use_llm else (None, None)
        paid_rates = (money_rate("LLM_PAID_INPUT_USD"), money_rate("LLM_PAID_OUTPUT_USD")) if use_llm else (None, None)
        report = {
            "split": args.split,
            "dataset": path.name,
            "n_reviews": len(reviews),
            "auto_language": evaluate_detection(reviews),
            "llm_requested": use_llm,
            "llm_delay_seconds": args.delay_seconds if use_llm else None,
            "models": {},
        }
        predictions = []
        with httpx.Client(timeout=30) as client:
            llm = LLMModel.from_env(client, max_retry_wait=args.max_retry_wait_seconds) if use_llm else LLMModel(None)
            if use_llm and llm.complete is None:
                raise ValueError("Set LLM_BASE_URL, LLM_MODEL, and LLM_API_KEY for a hosted provider, or use --models classic.")
            analyzer = Analyzer(ClassicModel(train_path), llm, thresholds)
            for model in dict.fromkeys(args.models):
                rows = evaluate_model(analyzer, model, reviews, args.delay_seconds)
                score = score_rows(rows)
                score["threshold"] = thresholds[model]
                score["model_id"] = os.getenv("LLM_MODEL") if model == "llm" else "char-tfidf-logistic-regression"
                score["cost"] = score_cost(rows, model, rates, paid_rates)
                score["missing_predictions"] = sum(row["predicted_overall"] is None for row in rows)
                score["by_language"] = {}
                for lang in LANGUAGES:
                    language_rows = [row for row in rows if row["lang"] == lang]
                    if language_rows:
                        score["by_language"][lang] = score_rows(language_rows)
                if args.split == "dev":
                    score["development_threshold_choice"] = recommend_threshold(rows)
                report["models"][model] = score
                predictions.extend(rows)
        write_artifacts(args.out, report, predictions)
    except (OSError, ValueError) as error:
        parser.exit(2, f"Evaluation stopped: {error}\n")
    print(f"{args.split}: {len(reviews)} reviews from {path.name}")
    print("Model       Macro-F1     Raw F1    Median ms     P95 ms    Tier USD/1K   Paid est. USD/1K")
    for model, score in report["models"].items():
        cost = score["cost"]
        tier = cost["usd_per_1000_reviews"]
        paid = (cost["paid_equivalent"] or {}).get("usd_per_1000_reviews")
        tier_text = "unavailable" if tier is None else f"{tier:.6f}"
        paid_text = "unavailable" if paid is None else f"{paid:.6f}"
        print(
            f"{model:10} {score['macro_f1']:9.4f} {score['raw_macro_f1']:10.4f}"
            f" {score['median_latency_ms']:12.3f} {score['p95_latency_ms']:10.3f} {tier_text:>13} {paid_text:>17}"
        )
        if score["missing_predictions"]:
            print(f"{model}: {score['missing_predictions']} missing predictions. See uncertainty_reasons in the report.")
    print(f"Reports saved to {args.out}")


if __name__ == "__main__":
    main()
