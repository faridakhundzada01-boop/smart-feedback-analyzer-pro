# Submission checklist

| Rubric | Weight | Evidence |
|---|---:|---|
| Functionality | 25 | Four sentiments, four aspects with quotes, AZ/EN and RU, uncertainty, FastAPI endpoints, and Streamlit charts. Batch tests cover 520 rows and both export formats. |
| Measurement and comparison | 20 | [Held-out report](artifacts/evaluation.json) and [144 predictions](artifacts/predictions.csv) cover both models, confusion matrices, costs, latency, and language breakdowns. |
| Model choice and error analysis | 15 | [Ten test errors](artifacts/error_analysis_10.md) and the trade-off discussion in the README. |
| Code and architecture | 15 | Separate parsing, model, API, UI, and evaluation code with automated tests and a local secret configuration. |
| Reflection | 15 | README answers on sarcasm, model selection, and independent test labeling. |
| README and reproducibility | 10 | Run commands, pinned requirements, seed, signed-off CSV, evaluation script, configuration example, screenshots, and local commit history. Public access still needs verification. |

The local work covers the required implementation and evidence. A grader decides the score. Russian support and the limited sarcasm rule are implemented. Cache, Docker packaging, a Hugging Face Spaces deployment, and a measured prompt-version comparison are optional bonuses still open.

## Before submitting

The [public repository](https://github.com/faridakhundzada01-boop/smart-feedback-analyzer-pro) contains the [static Pages demo](https://faridakhundzada01-boop.github.io/smart-feedback-analyzer-pro/). It displays saved predictions. Live scoring uses the local setup in the README.

1. Create an empty public GitHub repo, push the tracked work, then open it signed out. The CSV is the canonical test set. The local Excel workbook and its lock file are ignored. Close Excel after saving or discarding your edits to clear the active lock.
2. Host FastAPI and Streamlit. Start FastAPI with `uvicorn src.api:app --host 0.0.0.0 --port $PORT` and Streamlit with `streamlit run app.py --server.address 0.0.0.0 --server.port $PORT` on their respective services. Set Streamlit’s `FEEDBACK_API_URL` to the reachable API URL. Set Gemini credentials only in the API host’s secret settings and use `gemini-3.5-flash-lite` if enabling live Model B. A Model A-only demo can still show saved results for both models. State clearly which models are live.
3. Test the hosted link signed out. Run a single review, upload the provided CSV with Model A, check both exports, and open Model comparison. Put the public demo URL near the top of the README and confirm it works from the public repo. Check your invitation deadline.
4. Open the [official form](https://forms.gle/aVp1Zv1YsJ14sAgd7). The current form asks for **Ad və Soyad** (full name), **GitHub Public Repository Linki** (public repo URL), and **Təsdiq** (confirm the work is publicly accessible). All three are required. The form has no separate demo or summary field.

## Note to adapt

I built a review analyzer for Azerbaijani, English, and Russian. It shows which parts of a review are positive or negative and quotes the text behind each label. I compared TF-IDF and Gemini on 72 reviews after manually reviewing the labels. Gemini reached 0.934 macro-F1, while the local model ran faster and incurred no API charge. The README explains where the models made mistakes and links to the demo.
