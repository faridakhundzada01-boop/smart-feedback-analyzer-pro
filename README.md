# Smart Feedback Analyzer Pro

Analyze customer reviews in Azerbaijani, English, and Russian. Each result contains an overall sentiment, the mentioned aspects with individual sentiment labels and short evidence quotes, and an uncertainty flag. The dashboard handles single reviews and CSV files. The evaluation script compares a local classifier with an LLM API.

## Run locally

Use Python 3.12. From the project directory in PowerShell:

```powershell
python -m venv .venv
& .venv/Scripts/python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

On macOS or Linux, use `.venv/bin/python` for the commands below and `cp .env.example .env` to copy the configuration. Keep the real `.env` out of Git. Model A works with the example configuration.

Start FastAPI in one terminal and Streamlit in a second terminal from the same directory:

```powershell
& .venv/Scripts/python.exe -m uvicorn src.api:app --port 8000
& .venv/Scripts/python.exe -m streamlit run app.py --server.port 8501
```

Open the [dashboard](http://localhost:8501) or the [API docs](http://localhost:8000/docs). If the API runs elsewhere, set `FEEDBACK_API_URL` in `.env`. The [sample CSV](data/sample_batch_500.csv) contains 500 generated reviews. Run `python scripts/seed_data.py` to regenerate starter data with seed 42. The generator preserves an existing test CSV.

### Configure Model B

Set `LLM_BASE_URL`, `LLM_MODEL`, and the provider's `LLM_API_KEY` in `.env`. The included transport supports Chat Completions endpoints with JSON object mode. A different API can supply a transport that returns the response text and observed token counts. Configure `LLM_INPUT_USD_PER_MILLION` and `LLM_OUTPUT_USD_PER_MILLION` using the provider's published USD rates for the selected model. Restart FastAPI after changing the configuration. Requests for Model B send the review text to the configured provider. [Chat Completions API reference](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create)

### API

| Method and path | Input and output |
|---|---|
| `GET /health` | Startup status and which models are configured. The provider flag reports configuration availability. |
| `POST /analyze` | JSON containing `text`, optional `lang` (`auto`, `az`, `en`, `ru`), and optional `model` (`classic`, `llm`). Returns sentiment, evidence, uncertainty, and timing. |
| `POST /batch` | Multipart upload in `file`. A UTF-8 CSV requires `text` and can include `id` and `lang`. Query parameters are `model`, `lang`, and `output=csv` or `output=json`. A nonblank row language overrides the query default. The response preserves row order and reports per-row failures. |

Example request:

```json
{"text":"Məhsul əladır, amma çatdırılma 5 gün gecikdi.","lang":"az","model":"classic"}
```

Batch accepts up to 2,000 rows and 12 MiB. It accepts quoted multiline reviews and a UTF-8 byte order mark. CSV protects spreadsheet cells that start with formula characters. JSON preserves the original text. Live LLM batches are limited to six concurrent calls per request and can take longer than local classification.

## How the models work

**Model A** normalizes Unicode and spacing while preserving Azerbaijani and Cyrillic letters. It feeds character 2–5-gram TF-IDF features into class-balanced logistic regression. A separate clause and keyword rule finds aspects, extracts evidence, and handles a small set of negation and sarcasm cues. Opposing aspect tones can override the overall classifier's label to `mixed`. Confidence is the classifier's probability for the label returned, including after a rule override. This probability comes from synthetic training data and has not been calibrated against real customer reviews.

**Model B** requests JSON and validates it against the same Pydantic types used in the API. A quote must appear verbatim in the original review. Invalid data gets one retry. If both replies fail validation, the API returns `invalid_model_output`. Transport and authentication failures return `provider_error`. Confidence is the LLM's own score for its overall label. It is a separate signal from the classifier probability.

A low score sets `uncertain` and retains the proposed label and evidence for review. If analysis produces no valid prediction, the label and confidence are empty. The classic cutoff was selected on development data by taking the highest threshold that retained at least 80% of those reviews, then rounding down to four decimal places. Model B has a provisional default of 0.65 until its provider is evaluated on the development split.

## Reproduce evaluation

```powershell
& .venv/Scripts/python.exe -m pytest -q
& .venv/Scripts/python.exe eval.py --split dev --models classic --out artifacts/dev
```

For a live comparison, run `python eval.py --split dev --out artifacts/dev` after configuring Model B. Read `development_threshold_choice.threshold` for each model in the JSON report and set the chosen thresholds in `.env`. A missing recommendation means the model could not reach the development coverage target. Investigate that on development data before freezing the configuration. Then fill and freeze [the test CSV](data/test_labeled.csv) using the [labeling guide](docs/labeling_guide.md), and run `python eval.py`. The default command expects a valid manual test set and configurations for both models.

The report includes overall macro-F1, confusion counts, per-language results, aspect presence F1, aspect sentiment macro-F1, and a separate language-detection check. Models receive the gold language for the sentiment comparison. The primary macro-F1 treats uncertain or missing predictions as missed labels, and the confusion matrix shows both in dedicated columns. Raw macro-F1 includes low-confidence labels. Aspect scores include all valid returned aspect predictions. Latency covers analysis per review, with median and p95 summaries. LLM cost uses observed input and output token usage, including charged retries that report usage, at the configured rates. Aggregate cost is unavailable when rates or complete token counts are missing.

### Recorded development run

| Metric | Model A | Model B |
|---|---:|---|
| Labeled development reviews | 48 | Awaiting live run |
| Overall macro-F1 | 0.420 | Unavailable |
| Raw overall macro-F1 | 0.523 | Unavailable |
| Aspect detection F1 | 0.982 | Unavailable |
| Aspect sentiment macro-F1 | 0.763 | Unavailable |
| Coverage | 81.25% | Unavailable |
| Median / p95 latency | 0.815 / 1.471 ms | Unavailable |
| API cost per 1,000 reviews | $0.00 | Unavailable |

These figures come from the saved [evaluation](artifacts/evaluation.json) and [row-level predictions](artifacts/predictions.csv). They describe the authored development set and one local run. Model A uses local compute. The held-out test set and live LLM comparison are pending. See [ten observed development errors](artifacts/error_analysis_10.md).

### How does sarcasm fool the models?

Words like “wonderful” can look positive even when they introduce a complaint. Model A checks for praise combined with certain lateness expressions. Model B's prompt tells it to interpret the complaint in context. In development reviews `dev-011`, `dev-027`, and `dev-043`, Model A returned negative raw labels with negative delivery aspects. All three fell below the confidence cutoff. The narrow pattern can miss sarcasm without a clear delay cue. Model B's behavior on sarcasm remains to be measured with a live provider.

### Which model would I choose?

Use Model A as the current default for local, inexpensive triage. Its development run measured sub-millisecond median analysis without paid API calls, with clear misses on indirect wording and a modest raw macro-F1. Use the frozen test set to decide whether Model B improves accuracy enough to justify its latency and cost. Compare language-specific results and uncertainty coverage alongside the aggregate scores before switching or sending selected reviews to Model B.

### How do we keep the test set balanced and independent?

The labeling template reserves 24 reviews per language and six reviews per sentiment within each language. Those numbers are sampling targets. Reviewers assign the actual labels from the text and document the achieved counts. They check ambiguous reviews with a second reader or a blind second pass before viewing predictions. The seed generator keeps training, development, and demo data separate and preserves edits to the manual test file. The final evaluation rejects exact normalized overlaps with those three files. A manual pass checks paraphrases and translations. Train on the training file, tune on the development file, then freeze the configuration and evaluate the manual holdout once.

## Demo screenshots and submission

[Single review with evidence](artifacts/screenshots/single_review.png) · [520-review batch](artifacts/screenshots/batch_comparison.png) · [Model comparison](artifacts/screenshots/model_comparison.png)

- [x] Run `pytest` and verify a 520-row batch, including row order, isolated errors, and both export formats.
- [x] Capture the working local dashboard in `artifacts/screenshots/`.
- [ ] Complete and freeze the manual test labels. Configure the LLM API, select its development cutoff, and run `eval.py` for both models.
- [ ] Refresh the README results, ten-case analysis, and comparison screenshot after the final run.
- [ ] Verify the public GitHub repo and demo from a clean session. Submit the links through the [official form](https://forms.gle/aVp1Zv1YsJ14sAgd7).
