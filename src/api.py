import csv
import io
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Literal

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import Response
from pydantic import ValidationError

from .analyzer import Analyzer, configured_thresholds
from .classic_model import ROOT, ClassicModel
from .llm_model import LLMModel
from .schemas import AnalyzeRequest, AnalyzeResponse, LanguageChoice, ModelName

MAX_UPLOAD_BYTES = 12 * 1024 * 1024
MAX_ROWS = 2000
CSV_FIELDS = (
    "row", "id", "text", "lang", "overall", "aspects", "confidence", "uncertain",
    "uncertain_reason", "model", "latency_ms", "error",
)


def read_batch(content: bytes) -> list[dict]:
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "CSV must be 12 MiB or smaller.")
    try:
        reader = csv.reader(io.StringIO(content.decode("utf-8-sig"), newline=""), strict=True)
        header = [column.strip() for column in next(reader, [])]
        if "text" not in header or len(set(header)) != len(header):
            raise HTTPException(422, "CSV needs a text column and unique column names.")
        rows = []
        for index, cells in enumerate(reader, start=1):
            if index > MAX_ROWS:
                raise HTTPException(413, f"CSV must contain {MAX_ROWS:,} reviews or fewer.")
            values = dict(zip(header, cells))
            rows.append({
                "row": index,
                "id": values.get("id", ""),
                "text": values.get("text", ""),
                "lang": values.get("lang", "").strip(),
                "error": "Wrong number of CSV cells." if len(cells) != len(header) else None,
            })
    except UnicodeDecodeError:
        raise HTTPException(422, "CSV must be UTF-8 encoded.") from None
    except csv.Error:
        raise HTTPException(422, "CSV contains a malformed record.") from None
    if not rows:
        raise HTTPException(422, "CSV must contain at least one review.")
    return rows


def analyze_row(analyzer: Analyzer, row: dict, model: ModelName, default_lang: LanguageChoice) -> dict:
    error = row["error"]
    if error is None:
        try:
            review = AnalyzeRequest(text=row["text"], lang=row["lang"] or default_lang, model=model)
        except ValidationError as exc:
            error = "; ".join(f"{item['loc'][0]}: {item['msg']}" for item in exc.errors())
    if error is not None:
        return {
            **{key: None for key in CSV_FIELDS},
            "row": row["row"], "id": row["id"], "text": row["text"],
            "model": model, "aspects": [], "error": error,
        }
    result, _ = analyzer.analyze(review)
    return {
        "row": row["row"],
        "id": row["id"],
        **result.model_dump(),
        "error": result.uncertain_reason if result.overall is None else None,
    }


def csv_cell(value):
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    if isinstance(value, str) and value.startswith(("\t", "\r", "\n")):
        return "'" + value
    return value


def encode_csv(rows: list[dict]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=CSV_FIELDS)
    writer.writeheader()
    for row in rows:
        fields = {key: csv_cell(value) for key, value in row.items()}
        fields["aspects"] = json.dumps(row["aspects"], ensure_ascii=False)
        writer.writerow(fields)
    return buffer.getvalue().encode("utf-8-sig")


def create_app(analyzer: Analyzer | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI):
        load_dotenv(ROOT / ".env")
        with httpx.Client(timeout=30) as client:
            application.state.analyzer = analyzer or Analyzer(
                ClassicModel(), LLMModel.from_env(client), configured_thresholds()
            )
            yield

    application = FastAPI(title="Smart Feedback Analyzer Pro", lifespan=lifespan)

    @application.get("/health")
    def health(request: Request):
        return {"status": "ok", "models": {"classic": True, "llm": request.app.state.analyzer.llm.complete is not None}}

    @application.post("/analyze", response_model=AnalyzeResponse)
    def analyze(review: AnalyzeRequest, request: Request):
        result, _ = request.app.state.analyzer.analyze(review)
        return result

    @application.post("/batch")
    def batch(
        request: Request,
        file: UploadFile,
        model: ModelName = "classic",
        lang: LanguageChoice = "auto",
        output: Literal["csv", "json"] = "json",
    ):
        rows = read_batch(file.file.read(MAX_UPLOAD_BYTES + 1))
        selected = request.app.state.analyzer

        def process(row):
            return analyze_row(selected, row, model, lang)

        if model == "llm" and selected.llm.complete is not None:
            with ThreadPoolExecutor(max_workers=6) as workers:
                results = list(workers.map(process, rows))
        else:
            results = [process(row) for row in rows]
        if output == "csv":
            return Response(
                encode_csv(results),
                media_type="text/csv",
                headers={"Content-Disposition": 'attachment; filename="feedback_results.csv"'},
            )
        return {"count": len(results), "error_count": sum(row["error"] is not None for row in results), "results": results}

    return application


app = create_app()
