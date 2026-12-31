# Smart Feedback Analyzer Pro

Analyze customer reviews in Azerbaijani, English, and Russian. Each result contains an overall sentiment, the mentioned aspects with individual sentiment labels and short evidence quotes, and an uncertainty flag. The dashboard handles single reviews and CSV files. The evaluation script compares a local classifier with an LLM API.

## Run locally

Use Python 3.12. From the project directory in PowerShell:

```powershell
python -m venv .venv
& .venv/Scripts/python.exe -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

On macOS or Linux, use `.venv/bin/python` for the commands below and `cp .env.example .env` to copy the configuration. Keep the real `.env` out of Git. Model A works with the example configuration.

Start FastAPI in one terminal and Streamlit in a second terminal from the same directory:

```powershell
& .venv/Scripts/python.exe -m uvicorn src.api:app --port 8000
& .venv/Scripts/python.exe -m streamlit run app.py --server.port 8501
```

Open the [dashboard](http://localhost:8501) or the [API docs](http://localhost:8000/docs). If the API runs elsewhere, set `FEEDBACK_API_URL` in `.env`. The [sample CSV](data/sample_batch_500.csv) contains 500 generated reviews. Run `python scripts/seed_data.py` to regenerate starter data with seed 42. The generator preserves an existing test CSV.

### Configure a free-tier provider

Fill in `LLM_API_KEY`, `LLM_MODEL`, and `LLM_BASE_URL` in your local `.env`. Choose a chat model with JSON object mode available to your account. The free-tier quota depends on the model and account. Check how many requests you have before the 48-review development calibration and 72-review final run. Restart FastAPI after changing its environment. Model A works without these settings.

| Provider | `LLM_BASE_URL` | Provider docs |
|---|---|---|
| Gemini | `https://generativelanguage.googleapis.com/v1beta/openai/` | [Compatibility guide](https://ai.google.dev/gemini-api/docs/openai) · [Rate limits](https://ai.google.dev/gemini-api/docs/rate-limits) |
| Groq | `https://api.groq.com/openai/v1` | [Compatibility guide](https://console.groq.com/docs/openai) · [Rate limits](https://console.groq.com/docs/rate-limits) |

Set `LLM_INPUT_USD_PER_MILLION` and `LLM_OUTPUT_USD_PER_MILLION` to `0` if your selected tier is confirmed free. Leave them blank if the rate is unknown. To report a paid equivalent alongside the configured tier, set `LLM_PAID_INPUT_USD_PER_MILLION` and `LLM_PAID_OUTPUT_USD_PER_MILLION` from the provider's published prices. Any of the four rates can use the `_PER_1K` suffix instead of `_PER_MILLION`. Use one unit per rate.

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

**Model B** requests JSON and validates it against the same Pydantic types used in the API. Evidence must appear verbatim in the review. Invalid data gets one retry. The API reports missing configuration, rate limits, transport failures, and invalid output separately. The LLM supplies its own confidence score for the overall label.

A low score sets `uncertain` and retains the proposed label and evidence for review. If analysis produces no valid prediction, the label and confidence are empty. The classic cutoff was selected on development data by taking the highest threshold that retained at least 80% of those reviews, then rounding down to four decimal places. Model B has a provisional default of 0.65 until its provider is evaluated on the development split.

## Reproduce evaluation

```powershell
& .venv/Scripts/python.exe -m pytest -q
& .venv/Scripts/python.exe eval.py --split dev --models classic --out .cache/classic-dev
```

The test command checks the CSV before making API calls. You can also run `python eval.py --check-data` offline to see the final counts and check for normalized duplicates. The [labeling guide](docs/labeling_guide.md) covers ambiguous cases.

LLM evaluation runs sequentially. `--delay-seconds` adds a pause between LLM reviews and defaults to 0. HTTP 429 responses can trigger up to two retries per review, honoring `Retry-After` within the default 60-second total wait budget. A provider asking for a longer wait produces a `rate_limited` row and evaluation continues. Adjust the pause to your quota. If the daily limit has been exhausted, wait for the reset before running again.

The report uses the labeled language for the comparison and checks auto detection separately. It reports overall and per-language macro-F1, confusion counts, aspect F1, coverage, and median/p95 latency. In primary macro-F1, uncertainty and missing answers count as missed predictions. Raw macro-F1 includes low-confidence labels. Retry wait counts toward review latency. The pause between reviews is excluded.

The cost columns distinguish the charge implied by the configured tier from the paid equivalent. Both use observed input and output token counts, including inference retries that report usage. Rejected 429 requests are counted separately. A confirmed zero-rate run shows `$0.00`; this comes from the configured tier, since the endpoint supplies no billing receipt. Paid totals are unavailable when rates or usage are incomplete.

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

These figures come from the saved [evaluation](artifacts/evaluation.json) and [row-level predictions](artifacts/predictions.csv) for `split: dev`. Model A uses local compute. The held-out run and live Model B comparison are pending. See [ten observed development errors](artifacts/error_analysis_10.md).

### How does sarcasm fool the models?

Words like “wonderful” can look positive even when they introduce a complaint. Model A checks for praise combined with certain lateness expressions. Model B's prompt tells it to interpret the complaint in context. In development reviews `dev-011`, `dev-027`, and `dev-043`, Model A returned negative raw labels with negative delivery aspects. All three fell below the confidence cutoff. The narrow pattern can miss sarcasm without a clear delay cue. Model B's behavior on sarcasm remains to be measured with a live provider.

### Which model would I choose?

Use Model A as the current default for local, inexpensive triage. Its development run measured sub-millisecond median analysis without paid API calls, with clear misses on indirect wording and a modest raw macro-F1. Use the frozen test set to decide whether Model B improves accuracy enough to justify its latency and cost. Compare language-specific results and uncertainty coverage alongside the aggregate scores before switching or sending selected reviews to Model B.

### How do we keep the test set balanced and independent?

The labeling template reserves 24 reviews per language and six reviews per sentiment within each language. Those numbers are sampling targets. Reviewers assign the actual labels from the text and document the achieved counts. They check ambiguous reviews with a second reader or a blind second pass before viewing predictions. The seed generator keeps training, development, and demo data separate and preserves edits to the manual test file. The final evaluation rejects exact normalized overlaps with those three files. A manual pass checks paraphrases and translations. Train on the training file, tune on the development file, then freeze the configuration and evaluate the manual holdout once.

## Final run and submission

[Single review with evidence](artifacts/screenshots/single_review.png) · [520-review batch](artifacts/screenshots/batch_comparison.png) · [Model comparison](artifacts/screenshots/model_comparison.png)

Before the final run, use the [72-row template](data/test_labeled.csv) to collect 24 independent reviews per language. Label the text before looking at any predictions. Leave aspect cells blank for absent aspects and aim for six of each overall sentiment per language. Check train, dev, and demo for duplicate reviews, paraphrases, and translations. Review ambiguous cases and freeze the file.

Create an empty public GitHub repo and set its URL as `origin` once with `git remote add origin` followed by your repository URL. After entering your provider settings and finishing manual labels, run:

```powershell
& .venv/Scripts/python.exe eval.py --split dev --models llm --delay-seconds 8 --out .cache/llm-dev
& .venv/Scripts/python.exe eval.py --delay-seconds 8
git commit -am "Record final held-out evaluation"
git push -u origin HEAD:main
```

Between the first and second commands, read `development_threshold_choice.threshold` from `.cache/llm-dev/evaluation.json` and set `LLM_CONFIDENCE_THRESHOLD` in `.env`. If the recommendation is absent or the provider returns missing predictions, resolve the quota or configuration issue on development data first. Eight seconds is a starting pause. Adjust it to the quota for your account.

Before committing, confirm `artifacts/evaluation.json` says `split: test` and contains both models' held-out results. Inspect missing predictions before reporting scores, update the results table and [error analysis](artifacts/error_analysis_10.md) from that run, and refresh the comparison screenshot. Review `git diff` for accidental personal information. Verify the public repo and hosted demo from a clean session, then submit both links through the [official form](https://forms.gle/aVp1Zv1YsJ14sAgd7).
