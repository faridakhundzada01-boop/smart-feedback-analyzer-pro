import csv
import json

import pytest

from eval import check_holdout, main, recommend_threshold, score_cost, score_rows
from src.classic_model import ROOT


def prediction(gold="positive", guess="positive", reason=None, confidence=0.9):
    return {
        "gold_overall": gold, "predicted_overall": guess,
        "confidence": confidence, "uncertain": reason is not None, "uncertain_reason": reason,
        "gold_aspects": {"price": "positive"},
        "predicted_aspects": [{"aspect": "price", "sentiment": "positive"}] if guess else [],
        "latency_ms": 4.0, "attempts": 1, "reported_attempts": 1,
        "input_tokens": 100, "output_tokens": 25,
    }


def test_abstentions_remain_in_denominator():
    rows = [
        prediction(), prediction("negative", "negative", "low_confidence"),
        prediction("neutral", None, "provider_error", None),
        prediction("mixed", "mixed"),
    ]
    score = score_rows(rows)
    assert score["macro_f1"] == 0.5
    assert score["raw_macro_f1"] == 0.75
    assert score["coverage"] == 0.5
    assert score["confusion_matrix"]["counts"] == [
        [1, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 1],
        [0, 0, 0, 0, 1, 0], [0, 0, 0, 1, 0, 0],
    ]
    assert score["aspect_detection_f1"] == pytest.approx(6 / 7)


def test_token_cost_and_missing_usage():
    rows = [prediction(), prediction()]
    cost = score_cost(rows, "llm", (2.0, 8.0))
    assert cost["usd_per_review"] == pytest.approx(0.0004)
    assert cost["usd_per_1000_reviews"] == pytest.approx(0.4)
    rows[1]["attempts"] = 2
    assert score_cost(rows, "llm", (2.0, 8.0))["usd_per_review"] is None
    assert score_cost(rows[:1], "llm", (None, 8.0))["usd_per_review"] is None
    assert score_cost(rows, "classic", (None, None))["usd_per_review"] == 0


def test_threshold_uses_development_coverage_floor():
    rows = [prediction()] * 4 + [prediction(guess="negative", confidence=0.4)]
    assert recommend_threshold(rows) == {"threshold": 0.9, "coverage": 0.8, "accepted_accuracy": 1.0}


def test_holdout_rejects_overlap(tmp_path):
    source = tmp_path / "training.csv"
    source.write_text("text\nTrain Review\n", encoding="utf-8")
    rows = [{"id": str(i), "text": f"Review {i}", "lang": ("az", "en", "ru")[i % 3]} for i in range(60)]
    rows[0]["text"] = " train  review "
    with pytest.raises(ValueError, match="also appears"):
        check_holdout(rows, [source])


def test_cli_refuses_unlabeled_test_and_runs_development(tmp_path, capsys):
    blank = tmp_path / "test_labeled.csv"
    blank.write_text("id,text,lang,overall,price,quality,delivery,service\n1,,en,,,,,\n", encoding="utf-8")
    with pytest.raises(SystemExit) as stopped:
        main(["--reviews", str(blank), "--models", "classic", "--out", str(tmp_path)])
    assert stopped.value.code == 2
    assert "manual overall label" in capsys.readouterr().err
    assert not (tmp_path / "evaluation.json").exists()
    main(["--split", "dev", "--reviews", str(ROOT / "data/dev_labeled.csv"), "--models", "classic", "--out", str(tmp_path)])
    report = json.loads((tmp_path / "evaluation.json").read_text(encoding="utf-8"))
    assert report["split"] == "dev"
    assert report["n_reviews"] == 48
    assert set(report["models"]["classic"]["by_language"]) == {"az", "en", "ru"}
    with (tmp_path / "predictions.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 48 and {row["split"] for row in rows} == {"dev"}
