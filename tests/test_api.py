"""HTTP surface: backward compatibility, the new endpoints, and the limits (P0-4, P0-7)."""
import base64

import cv2
import numpy as np
import pytest


def data_url(img):
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


def test_health_reports_the_model(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.get_json()
    assert body["status"] == "ok"
    assert "uptime_seconds" in body and "version" in body


def test_index_serves_the_page(client):
    r = client.get("/")
    assert r.status_code == 200
    assert b"Handwritten math solver" in r.data


def test_solve_keeps_the_original_fields(client, canvas_image):
    r = client.post("/solve", json={"image": data_url(canvas_image)})
    assert r.status_code == 200
    body = r.get_json()
    for key in ("symbols", "expression", "answer", "error", "corrected"):
        assert key in body, f"missing original field {key}"
    for key in ("status", "warnings", "confidence", "candidates"):
        assert key in body, f"missing new field {key}"
    assert body["symbols"] and len(body["symbols"][0]["top"]) == 3


def test_solve_rejects_a_missing_image(client):
    assert client.post("/solve", json={}).status_code == 400


def test_solve_rejects_rubbish_instead_of_crashing(client):
    r = client.post("/solve", json={"image": "data:image/png;base64,bm90YW5pbWFnZQ=="})
    assert r.status_code == 400
    assert "Could not read" in r.get_json()["error"]


def test_solve_ignores_an_unknown_method(client, canvas_image):
    r = client.post("/solve", json={"image": data_url(canvas_image), "method": "../etc/passwd"})
    assert r.status_code == 200
    assert r.get_json()["debug"]["method"] in ("otsu", "adaptive")


def test_oversized_upload_is_refused(client):
    big = b"x" * (7 * 1024 * 1024)
    r = client.post("/solve", data=big, content_type="application/json")
    assert r.status_code == 413


def test_resolve_recomputes_without_vision(client):
    tops = [[["/", 0.55], ["1", 0.40]], [["2", 0.95]], [["+", 0.93]], [["3", 0.90]]]
    r = client.post("/resolve", json={"symbols": tops, "corrections": {"0": "1"}})
    assert r.status_code == 200
    body = r.get_json()
    assert body["expression"] == "12+3"
    assert body["answer"] == "15"


@pytest.mark.parametrize("payload,code", [
    ({}, 400),
    ({"symbols": []}, 400),
    ({"symbols": [[["1", 0.9]]], "corrections": {"0": "z"}}, 400),
    ({"symbols": [[["1", 0.9]]], "corrections": {"9": "1"}}, 400),
    ({"symbols": [[["1", 0.9]]], "corrections": {"x": "1"}}, 400),
])
def test_resolve_validates_its_input(client, payload, code):
    assert client.post("/resolve", json=payload).status_code == code


def test_feedback_stores_a_crop(client, tmp_path, monkeypatch):
    import app as app_module
    monkeypatch.setattr(app_module, "COLLECTED", str(tmp_path))
    crop = np.full((40, 30), 255, np.uint8)
    cv2.circle(crop, (15, 20), 8, 0, -1)
    r = client.post("/feedback", json={"image": data_url(crop), "label": "."})
    assert r.status_code == 200
    assert r.get_json()["saved"] is True
    assert list((tmp_path / "dot").glob("*.png"))


def test_feedback_refuses_an_unknown_label(client):
    crop = np.full((20, 20), 255, np.uint8)
    assert client.post("/feedback", json={"image": data_url(crop), "label": "../x"}).status_code == 400


def test_rate_limit_eventually_trips(client, canvas_image, monkeypatch):
    import app as app_module
    monkeypatch.setattr(app_module, "RATE_LIMIT_PER_MIN", 3)
    app_module._hits.clear()
    url = data_url(canvas_image)
    codes = [client.post("/solve", json={"image": url}).status_code for _ in range(5)]
    assert 429 in codes
    app_module._hits.clear()
