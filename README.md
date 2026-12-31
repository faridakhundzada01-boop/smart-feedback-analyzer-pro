# Smart Feedback Analyzer Pro

[Public GitHub repository](https://github.com/faridakhundzada01-boop/smart-feedback-analyzer-pro) · [GitHub Pages demo](https://faridakhundzada01-boop.github.io/smart-feedback-analyzer-pro/) · [HTML source](docs/index.html)

The static demo shows saved predictions and lets you switch among Azerbaijani, English, and Russian reviews. For live scoring, run FastAPI and Streamlit locally using the instructions below.

Analyze customer reviews in Azerbaijani, English, and Russian. For each review, see the overall sentiment, which aspects were mentioned, and a short quote for each aspect. The dashboard supports single reviews and CSV uploads. See the [submission checklist](SUBMISSION.md) for hosting and form requirements.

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

**Model B** requests JSON and validates it against the same Pydantic types used in the API. Evidence must appear verbatim in the review. A long quote with one dropped internal letter can be restored when the source excerpt matches uniquely. Other invalid output gets one retry. The LLM supplies its own confidence score for the overall label.

A low score sets `uncertain` and retains the proposed label and evidence for review. If analysis produces no valid prediction, the label and confidence are empty. We selected both cutoffs by taking the highest threshold that retained at least 80% of development reviews. Model A uses 0.2841 after rounding down. Gemini 3.5 Flash-Lite used 0.90, retaining all 48 development reviews after two provider errors were retried. No held-out labels were used to select either cutoff.

## Reproduce evaluation

```powershell
& .venv/Scripts/python.exe -m pytest -q
& .venv/Scripts/python.exe eval.py --split dev --models classic --out .cache/classic-dev
```

The test command checks the CSV before making API calls. You can also run `python eval.py --check-data` offline to see the final counts and check for normalized duplicates. The [labeling guide](docs/labeling_guide.md) covers ambiguous cases.

LLM evaluation runs sequentially. `--delay-seconds` adds a pause between LLM reviews and defaults to 0. HTTP 429 responses can trigger up to two retries per review, honoring `Retry-After` within the default 60-second total wait budget. A provider asking for a longer wait produces a `rate_limited` row and evaluation continues. Adjust the pause to your quota. If the daily limit has been exhausted, wait for the reset before running again.

The report uses the labeled language for the comparison and checks auto detection separately. It reports overall and per-language macro-F1, accuracy, confusion counts, aspect F1, coverage, and median/p95 latency. In the primary macro-F1 and accuracy, uncertainty and missing answers count as missed predictions. Raw scores include low-confidence labels. Retry wait counts toward review latency. The pause between reviews is excluded.

The cost columns distinguish the charge implied by the configured tier from the paid equivalent. Both use observed input and output token counts, including inference retries that report usage. Rejected 429 requests are counted separately. A confirmed zero-rate run shows `$0.00`; this comes from the configured tier, since the endpoint supplies no billing receipt. Paid totals are unavailable when rates or usage are incomplete.

### Held-out results

Both models returned valid predictions for all 72 signed-off reviews. The Google Gemini endpoint returned HTTP 404 for the original `gemini-2.5-flash` model choice. The project owner approved Gemini 3.5 Flash-Lite for this evaluation. [Google’s model notice](https://ai.google.dev/gemini-api/docs/models/gemini-2.5-flash)

| Metric | Model A | Model B |
|---|---:|---:|
| Provider and model | Local character TF-IDF + logistic regression | Google Gemini, `gemini-3.5-flash-lite` |
| Valid predictions | 72 / 72 | 72 / 72 |
| Overall macro-F1 | 0.1278 | 0.9335 |
| Raw overall macro-F1 | 0.2092 | 0.9722 |
| Overall accuracy | 18.06% | 90.28% |
| Raw overall accuracy | 26.39% | 97.22% |
| Coverage | 80.56% | 93.06% |
| Aspect detection F1 | 0.2178 | 0.8452 |
| Aspect sentiment macro-F1 | 0.0333 | 0.7037 |
| Matched aspect sentiment accuracy | 18.18% | 91.55% |
| Median / p95 latency | 0.976 / 1.791 ms | 694.955 / 2844.472 ms |
| Configured-tier API cost per 1,000 reviews | $0.00 | $0.00 |
| Estimated paid API equivalent per 1,000 reviews | N/A | $0.3313 |

| Language | Model | Reviews | Macro-F1 | Accuracy | Coverage | Aspect detection F1 | Aspect sentiment F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| Azerbaijani (`az`) | A | 24 | 0.0800 | 16.67% | 87.50% | 0.1333 | 0.0000 |
| Azerbaijani (`az`) | B | 24 | 0.9091 | 87.50% | 91.67% | 0.8364 | 0.6735 |
| English (`en`) | A | 24 | 0.1643 | 25.00% | 83.33% | 0.2162 | 0.0417 |
| English (`en`) | B | 24 | 0.9080 | 87.50% | 91.67% | 0.8070 | 0.5224 |
| Russian (`ru`) | A | 24 | 0.1181 | 12.50% | 70.83% | 0.2941 | 0.0500 |
| Russian (`ru`) | B | 24 | 0.9773 | 95.83% | 95.83% | 0.8929 | 0.7891 |

Gemini reported 32,639 input tokens and 5,625 output tokens. The zero-rate figure uses Google’s published free-tier rates. The paid equivalent applies standard paid text-token rates and is a pricing estimate. [Google Gemini pricing](https://aistudio.google.com/docs/pricing#gemini-3.5-flash-lite)
One review, `test-012`, needed two targeted retry passes because Gemini dropped a letter from an evidence quote. The final pass restored the unique verbatim source span. The model's labels and confidence were preserved. Review latencies include the evaluation attempts recorded for each row. The separate auto-language check identified all 72 reviews correctly.

The [evaluation](artifacts/evaluation.json) and [predictions](artifacts/predictions.csv) above are from the held-out split. Model A's earlier 48-review development run had macro-F1 of 0.420 and raw macro-F1 of 0.523. The drop on held-out reviews illustrates the limits of its training examples. See [ten observed held-out errors](artifacts/error_analysis_10.md).

### How does sarcasm fool the models?

Words like “wonderful” can look positive when they introduce a complaint. Model A checks for praise combined with certain lateness expressions. That rule helped on the development delay examples. The local model still missed the held-out printer review `test-038`, where “Love opening” introduces evidence that the item was used. Gemini labeled that review negative, and misread the broken returns QR code in `test-014` as mixed. Its prompt asks it to interpret the situation around a compliment, and those two cases show where that approach worked and where it failed.

### Which model would I choose?

I would choose Model B for sentiment analysis on these reviews. Its held-out overall accuracy was 90.28%, and its median response time was about 695 ms. The estimated paid equivalent was about $0.33 per 1,000 reviews. Model A is useful as a low-latency local fallback, with a 0.976 ms median and no API charge. Its 18.06% accuracy makes it unsuitable for unattended decisions on this test set. For both models, I would route uncertain results to a person and verify performance on production reviews before deployment.

### How do we keep the test set balanced and independent?

The test CSV began as 72 original review drafts. We checked the drafts against training and development for exact matches and close wording, and reviewed the nearest pairs. The project owner manually reviewed and signed off the labels before evaluation. The resulting holdout has 24 reviews per language and six per sentiment within each language. The evaluation rechecked normalized duplicates against the training, development, and demo files. These authored reviews exercise a wider range of wording and scenarios than the training examples. They do not measure performance on a representative production sample.

## Final run and submission

[Single review with evidence](artifacts/screenshots/single_review.png) · [520-review batch](artifacts/screenshots/batch_comparison.png) · [Model comparison](artifacts/screenshots/model_comparison.png)

The batch screenshot shows CSV processing. The model comparison screenshot shows the final held-out results.

The [signed-off 72-row holdout](data/test_labeled.csv) is ready to reuse for reproducibility checks. For a new holdout, label its reviews before looking at any predictions. Leave absent aspects blank, check for paraphrases and translations across splits, and freeze the file before evaluation.

Create an empty public GitHub repo and set its URL as `origin` once with `git remote add origin` followed by your repository URL. After entering your provider settings and finishing manual labels, run:

```powershell
& .venv/Scripts/python.exe eval.py --split dev --models llm --delay-seconds 8 --out .cache/llm-dev
& .venv/Scripts/python.exe eval.py --delay-seconds 8
git commit -am "Record final held-out evaluation"
git push -u origin HEAD:main
```

Between the first and second commands, read `development_threshold_choice.threshold` from `.cache/llm-dev/evaluation.json` and set `LLM_CONFIDENCE_THRESHOLD` in `.env`. If the recommendation is absent or the provider returns missing predictions, resolve the quota or configuration issue on development data first. Eight seconds is a starting pause. Adjust it to the quota for your account.

To reproduce the Gemini run, set `LLM_MODEL=gemini-3.5-flash-lite` in the current shell or your local environment. The published text-token rates used for the estimate are $0.30 input and $2.50 output per million tokens. [Google Gemini pricing](https://aistudio.google.com/docs/pricing#gemini-3.5-flash-lite)

Before committing, check the report, review `git diff`, and verify the public repo and hosted demo from a signed-out session. Put the demo URL in this README and submit the public repo link through the [official form](https://forms.gle/aVp1Zv1YsJ14sAgd7).
