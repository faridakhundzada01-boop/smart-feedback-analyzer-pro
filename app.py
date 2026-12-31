import json
import os
from collections import Counter

import httpx
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.api import encode_csv
from src.classic_model import ROOT
from src.schemas import SENTIMENTS

load_dotenv(ROOT / ".env")
API_URL = os.getenv("FEEDBACK_API_URL", "http://127.0.0.1:8000").rstrip("/")
LANGUAGES = {"auto": "Auto detect", "az": "Azərbaycan dili (az)", "en": "English (en)", "ru": "Русский (ru)"}
MODELS = {"classic": "Model A · Classical", "llm": "Model B · LLM"}
EXAMPLE = "Məhsul əladır, amma çatdırılma 5 gün gecikdi."
MESSAGES = {
    "language_undetermined": "The language could not be detected. Choose a language and try again.",
    "low_confidence": "Low confidence. Review this prediction before using it.",
    "provider_error": "The configured LLM provider did not return a result.",
    "provider_unconfigured": "Model B needs a provider URL, model, and API key in .env. Model A is available now.",
    "rate_limited": "The LLM provider reached its rate limit. Retry after the quota resets or use Model A.",
    "invalid_model_output": "The LLM response failed validation after one retry.",
}


def request(path, *, method="GET", timeout=10, **kwargs):
    try:
        response = httpx.request(method, API_URL + path, timeout=timeout, **kwargs)
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as error:
        try:
            detail = error.response.json().get("detail")
        except ValueError:
            detail = None
        st.error(detail if isinstance(detail, str) else f"API request failed ({error.response.status_code}).")
    except httpx.RequestError:
        st.error("The API did not respond. Check that FastAPI is running and try again.")
    return None


def language_select(key):
    return st.selectbox("Review language", LANGUAGES, format_func=LANGUAGES.get, key=key,
                        help="Choose a language directly if a short or mixed-language review is hard to detect.")


def model_select(key):
    return st.selectbox("Model", MODELS, format_func=MODELS.get, key=key)


def display_review(result):
    if result["overall"] is not None:
        tone, confidence, timing = st.columns(3)
        tone.metric("Sentiment", result["overall"].title())
        confidence.metric("Model confidence", f"{result['confidence']:.1%}",
                          help="The models produce different kinds of scores. Use the uncertainty flag to decide when to review a result.")
        timing.metric("Time", f"{result['latency_ms']:.0f} ms")
    if result["uncertain"]:
        st.warning(MESSAGES.get(result["uncertain_reason"], "This result needs review."))
    if result["lang"] is not None:
        st.caption(f"Language · {LANGUAGES[result['lang']]}")
    if result["aspects"]:
        aspects = pd.DataFrame([
            {"Aspect": item["aspect"].title(), "Sentiment": item["sentiment"].title(), "Evidence": item["evidence"]}
            for item in result["aspects"]
        ])
        st.dataframe(aspects, hide_index=True, width="stretch")
    elif result["overall"] is not None:
        st.caption("No aspect detected. The overall sentiment is still shown above.")


def single_review(llm_available):
    with st.form("review_form"):
        text = st.text_area("Customer review", value=EXAMPLE, max_chars=4000, height=120)
        lang_column, model_column = st.columns(2)
        with lang_column:
            lang = language_select("single_lang")
        with model_column:
            model = model_select("single_model")
        compare = st.checkbox("Compare both models for this review", disabled=not llm_available)
        submitted = st.form_submit_button("Analyze review", type="primary")
    if submitted:
        st.session_state.review_results = []
        if not text.strip():
            st.warning("Enter a customer review first.")
        else:
            with st.spinner("Analyzing review…"):
                for selected in (MODELS if compare else (model,)):
                    result = request(
                        "/analyze", method="POST", timeout=140,
                        json={"text": text, "lang": lang, "model": selected},
                    )
                    if result is not None:
                        st.session_state.review_results.append(result)
    results = st.session_state.get("review_results", [])
    if len(results) == 1:
        st.subheader(MODELS[results[0]["model"]])
        display_review(results[0])
    elif results:
        for column, result in zip(st.columns(len(results)), results):
            with column:
                st.subheader(MODELS[result["model"]])
                display_review(result)


def batch_review():
    with st.form("batch_form"):
        file = st.file_uploader("Upload a UTF-8 CSV", type="csv", help="Required: text. Optional: id, lang.")
        lang_column, model_column = st.columns(2)
        with lang_column:
            lang = language_select("batch_lang")
        with model_column:
            model = model_select("batch_model")
        submitted = st.form_submit_button("Analyze CSV", type="primary")
    if submitted:
        st.session_state.pop("batch_results", None)
        if file is None:
            st.warning("Choose a CSV file first.")
        else:
            with st.spinner("Analyzing CSV…"):
                result = request(
                    "/batch", method="POST", timeout=900,
                    params={"model": model, "lang": lang, "output": "json"},
                    files={"file": (file.name, file.getvalue(), "text/csv")},
                )
                if result is not None:
                    st.session_state.batch_results = result
    batch = st.session_state.get("batch_results")
    if batch is None:
        st.download_button(
            "Download 500-review sample", (ROOT / "data/sample_batch_500.csv").read_bytes(),
            "sample_batch_500.csv", "text/csv",
        )
        return
    rows = batch["results"]
    counts = Counter(row["overall"] for row in rows if row["overall"] is not None)
    uncertain = sum(row["uncertain"] is True for row in rows)
    total, flagged, errors = st.columns(3)
    total.metric("Reviews", batch["count"])
    flagged.metric("Uncertain", uncertain)
    errors.metric("Row errors", batch["error_count"])
    chart = pd.DataFrame({
        "Sentiment": [label.title() for label in SENTIMENTS],
        "Reviews": [counts[label] for label in SENTIMENTS],
    })
    st.subheader("Sentiment distribution")
    st.caption("Includes low-confidence predictions. Rows without a sentiment are excluded.")
    st.bar_chart(chart, x="Sentiment", y="Reviews", color="#187759", height=230)
    frame = pd.DataFrame([
        {
            "Row": row["row"], "ID": row["id"], "Language": row["lang"], "Sentiment": row["overall"],
            "Aspects": ", ".join(f"{item['aspect']}: {item['sentiment']}" for item in row["aspects"]),
            "Error": row["error"], "Uncertain": row["uncertain"],
        }
        for row in rows
    ])
    st.dataframe(frame, hide_index=True, width="stretch")
    csv_column, json_column = st.columns(2)
    csv_column.download_button("Download results CSV", encode_csv(rows), "feedback_results.csv", "text/csv")
    json_column.download_button(
        "Download results JSON", json.dumps(batch, ensure_ascii=False, indent=2),
        "feedback_results.json", "application/json",
    )
    with st.expander("Inspect a batch review"):
        index = st.number_input("Row number", min_value=1, max_value=len(rows), step=1)
        row = rows[index - 1]
        st.text(row["text"])
        if row["error"] and row["uncertain_reason"] is None:
            st.error(row["error"])
        else:
            display_review(row)


def model_comparison():
    try:
        report = json.loads((ROOT / "artifacts/evaluation.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        st.info("Run eval.py to load measured model results.")
        return
    split = "Development" if report["split"] == "dev" else "Final test"
    st.caption(f"{split} results · {report['n_reviews']} labeled reviews")
    st.caption("Macro-F1 counts uncertain predictions as misses. Raw macro-F1 uses their proposed labels.")
    metrics = [
        ("Macro-F1", "macro_f1"),
        ("Raw macro-F1", "raw_macro_f1"),
        ("Overall accuracy", "overall_accuracy"),
        ("Aspect detection F1", "aspect_detection_f1"),
        ("Aspect sentiment F1", "aspect_sentiment_macro_f1"),
        ("Coverage", "coverage"),
        ("Evaluation confidence cutoff", "threshold"),
        ("Median latency (ms)", "median_latency_ms"),
        ("p95 latency (ms)", "p95_latency_ms"),
        ("Configured tier per 1,000 reviews (USD)", "usd_per_1000_reviews"),
        ("Paid estimate per 1,000 reviews (USD)", "paid_equivalent"),
    ]
    table = []
    for label, key in metrics:
        row = {"Metric": label}
        for model, title in MODELS.items():
            score = report["models"].get(model)
            value = None
            if score is not None:
                cost = score["cost"]
                if key == "paid_equivalent":
                    value = (cost.get(key) or {}).get("usd_per_1000_reviews")
                else:
                    value = score.get(key, cost.get(key))
            row[title] = "Unavailable" if value is None else f"{value:.3f}"
        table.append(row)
    st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch", height=430)
    coverage = []
    for model, score in report["models"].items():
        for lang, result in score["by_language"].items():
            coverage.append({
                "Model": MODELS[model], "Language": LANGUAGES[lang], "Reviews": result["n"],
                "Macro-F1": round(result["macro_f1"], 3), "Coverage": f"{result['coverage']:.0%}",
            })
    if coverage:
        st.subheader("By language")
        st.dataframe(pd.DataFrame(coverage), hide_index=True, width="stretch")
    if "llm" not in report["models"]:
        st.info("Model B has no recorded run for this dataset. Configure an LLM provider and run the evaluation to compare both models.")


def main():
    st.set_page_config(page_title="Smart Feedback Analyzer Pro", layout="wide")
    st.title("Smart Feedback Analyzer Pro")
    st.caption("Find what customers liked or disliked about price, quality, delivery, and service.")
    health = request("/health")
    llm_available = bool(health and health["models"]["llm"])
    if health and not llm_available:
        st.caption("Model A is ready. Add a provider URL, model, and API key to .env to enable Model B.")
    single, batch, comparison = st.tabs(["Single review", "Batch analysis", "Model comparison"])
    with single:
        single_review(llm_available)
    with batch:
        batch_review()
    with comparison:
        model_comparison()


if __name__ == "__main__":
    main()
