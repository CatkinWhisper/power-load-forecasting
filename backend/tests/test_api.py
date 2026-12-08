import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


def test_overview_statistics(client):
    r = client.get("/api/overview/statistics")
    assert r.status_code == 200
    body = r.json()
    assert body["code"] == 0
    assert body["data"]["rows"] > 0


def test_overview_series(client):
    r = client.get(
        "/api/overview/series",
        params={"start": "2018-01-01 00:00", "end": "2018-01-01 23:00"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["code"] == 0
    assert len(body["data"]) == 24


def test_forecast_returns_24_points(client):
    r = client.get("/api/forecast", params={"date": "2018-03-15", "model": "lstm"})
    assert r.status_code == 200
    body = r.json()
    assert body["code"] == 0
    assert len(body["data"]["points"]) == 24


def test_forecast_invalid_date_is_client_error(client):
    r = client.get("/api/forecast", params={"date": "2018-13-45", "model": "lstm"})
    assert r.status_code in (400, 422)


@pytest.mark.parametrize("date", ["2015-12-31", "2018-08-04"])
def test_forecast_date_out_of_range(client, date):
    r = client.get("/api/forecast", params={"date": date, "model": "lstm"})
    assert r.status_code == 400
    assert "可用范围" in r.json()["detail"]


def test_forecast_reports_source(client):
    r = client.get("/api/forecast", params={"date": "2018-03-15", "model": "lstm"})
    assert r.status_code == 200
    data = r.json()["data"]
    assert len(data["points"]) == 24
    assert data["source"] in {"model", "replay"}
    assert {"mae", "rmse", "mape"} <= set(data["metrics"])


def test_forecast_incomplete_day_returns_400(client):
    r = client.get("/api/forecast", params={"date": "2018-08-03", "model": "lstm"})
    assert r.status_code == 400
    assert "真实负荷不足" in r.json()["detail"]


def test_overview_series_invalid_date_returns_400(client):
    r = client.get(
        "/api/overview/series",
        params={"start": "not-a-date", "end": "2018-01-01"},
    )
    assert r.status_code == 400


def test_comparison_metrics(client):
    r = client.get("/api/comparison/metrics")
    assert r.status_code == 200
    assert r.json()["code"] == 0
    assert len(r.json()["data"]) >= 3


def test_ablation(client):
    r = client.get("/api/experiments/ablation")
    assert r.status_code == 200
    assert len(r.json()["data"]) == 8
