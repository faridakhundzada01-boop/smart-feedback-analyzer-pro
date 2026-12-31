# Project status

The local [assignment brief](docs/assignment.pdf) defines the six rubric categories. The project implements FastAPI, a Streamlit dashboard, and two sentiment models for Azerbaijani, English, and Russian. See the [README](README.md) for setup, results, and limitations.

## Evaluation record

- The 72 held-out texts began as original drafted reviews. We checked them against training and development for duplicates and close wording. The project owner manually reviewed and signed off the labels before the test run.
- Gemini 2.5 Flash returned HTTP 404. The project owner approved Gemini 3.5 Flash-Lite for the evaluation. The 48-review development run selected a confidence cutoff of 0.90.
- Both models returned 72 valid held-out predictions. Overall macro-F1 was 0.1278 for TF-IDF and 0.9335 for Gemini. The report, row-level predictions, ten error cases, and screenshots are in `artifacts/`.
- One Gemini evidence quote was re-anchored to a unique source excerpt after the model dropped a letter. The predicted sentiment, aspect, and confidence were preserved.

## Handoff

The CSV is the evaluation source. Excel workbooks and `.env` stay local. The public repository is [smart-feedback-analyzer-pro](https://github.com/faridakhundzada01-boop/smart-feedback-analyzer-pro). The static demo in `docs/index.html` shows precomputed results. FastAPI and Streamlit provide live local scoring. Official form submission remains a manual step.
