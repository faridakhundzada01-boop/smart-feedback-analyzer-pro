import csv
import io
import json

import pytest
from fastapi.testclient import TestClient

from src.analyzer import Analyzer
from src.api import create_app
from src.classic_model import ClassicModel
from src.llm_model import Completion, LLMModel


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app(Analyzer(ClassicModel(), LLMModel(None)))) as service:
        yield service


def upload(text: str):
    return {"file": ("reviews.csv", text.encode("utf-8-sig"), "text/csv")}


def test_health_and_russian_single_review(client):
    assert client.get("/health").json() == {"status": "ok", "models": {"classic": True, "llm": False}}
    response = client.post("/analyze", json={"text": "Товар хороший, но доставка задержалась.", "lang": "ru"})
    assert response.status_code == 200
    assert response.json()["overall"] == "mixed"
    assert response.json()["lang"] == "ru"
    assert client.post("/analyze", json={"text": "", "lang": "ru"}).status_code == 422
    missing = client.post("/analyze", json={"text": "great product", "model": "llm"}).json()
    assert missing["uncertain_reason"] == "provider_error" and missing["overall"] is None


def test_batch_520_preserves_order_and_isolates_row_errors(client):
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(["id", "text", "lang"])
    texts = [
        ("az", "Məhsul əladır, amma çatdırılma gecikdi."),
        ("en", "The quality was great,\nbut delivery was late."),
        ("ru", "Товар хороший, но доставка задержалась."),
    ]
    for index in range(520):
        lang, text = texts[index % len(texts)]
        if index == 0:
            text = ""
        if index == 240:
            lang = "unknown"
        writer.writerow([f"rev-{index}", text, lang])
    response = client.post("/batch", files=upload(buffer.getvalue()))
    assert response.status_code == 200
    batch = response.json()
    assert batch["count"] == 520 and batch["error_count"] == 2
    rows = batch["results"]
    assert [row["id"] for row in rows] == [f"rev-{index}" for index in range(520)]
    assert rows[0]["error"].startswith("text:")
    assert rows[240]["error"].startswith("lang:")
    assert rows[1]["lang"] == "en" and "\n" in rows[1]["text"]
    assert rows[-1]["row"] == 520 and rows[-1]["overall"] == "mixed"


def test_batch_csv_export_and_default_language(client):
    response = client.post("/batch?lang=en&output=csv", files=upload("id,text\n=7+1,Good product\n"))
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/csv")
    row, = csv.DictReader(io.StringIO(response.content.decode("utf-8-sig")))
    assert row["id"] == "'=7+1" and row["lang"] == "en"
    assert json.loads(row["aspects"])[0]["evidence"] == "Good product"


@pytest.mark.parametrize("content", ["review\nhello\n", "text,text\na,b\n", 'text\n"unclosed\n', "text\n"])
def test_batch_rejects_malformed_file(client, content):
    assert client.post("/batch", files=upload(content)).status_code == 422


def test_llm_batch_preserves_order_and_uses_strict_prediction():
    def fake_completion(messages):
        review = json.loads(messages[1]["content"])["review"]
        return Completion(json.dumps({
            "overall": "positive", "confidence": 0.92,
            "aspects": [{"aspect": "quality", "sentiment": "positive", "evidence": review}],
        }), (12, 8))

    analyzer = Analyzer(ClassicModel(), LLMModel(fake_completion))
    with TestClient(create_app(analyzer)) as service:
        result = service.post("/batch?model=llm", files=upload("text\nExcellent item\nGreat product\n")).json()
    assert [row["aspects"][0]["evidence"] for row in result["results"]] == ["Excellent item", "Great product"]
    assert result["error_count"] == 0
