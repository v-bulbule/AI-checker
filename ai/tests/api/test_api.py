import json
from pathlib import Path

from tests.api.conftest import H_ADMIN, H_CLIENT

FORM = json.loads((Path(__file__).parent.parent / "fixtures" / "proctth_visit2.json").read_text())


def test_health_is_public(client):
    assert client.get("/health").json()["status"] == "ok"


def test_ready_reports_checks(client):
    body = client.get("/ready").json()
    assert body["checks"]["storage"]["ok"] is True


def test_auth_required(client):
    r = client.get("/v1/version")
    assert r.status_code == 401 and r.json()["error"]["code"]
    assert client.get("/v1/version", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/v1/version", headers=H_CLIENT).status_code == 200


def test_admin_endpoints_reject_client_key(client):
    assert client.get("/v1/models/config", headers=H_CLIENT).status_code == 403
    assert client.get("/v1/models/config", headers=H_ADMIN).status_code == 200
    assert client.post("/v1/documents", headers=H_CLIENT, files={"file": ("a.txt", b"x")}).status_code == 403


def test_convert_visit2(client):
    r = client.post("/v1/convert/proctth", headers=H_CLIENT, json={"proctthForm": FORM})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["form"]["sections"] and body["warnings"] == []


def test_convert_rejects_garbage(client):
    r = client.post("/v1/convert/proctth", headers=H_CLIENT, json={"proctthForm": {"nothing": 1}})
    assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_proctth_form"


def test_validation_error_shape(client):
    r = client.post("/v1/check/field", headers=H_CLIENT, json={})
    assert r.status_code == 422 and r.json()["error"]["code"] == "validation_error"


def test_check_proctth_without_ai_reports_coverage(client):
    r = client.post("/v1/check/proctth", headers=H_CLIENT, json={"proctthForm": FORM, "options": {"enableAi": False}})
    assert r.status_code == 200, r.text
    cov = r.json()["coverage"]
    assert cov["checkedByAi"] == 0 and cov["warnings"]


def test_document_type_rejected_and_upload(client):
    assert client.post("/v1/documents", headers=H_ADMIN, files={"file": ("a.exe", b"x")}).status_code == 415
    r = client.post("/v1/documents", headers=H_ADMIN, files={"file": ("p.txt", b"")})
    assert r.status_code == 422
    assert client.get("/v1/documents/doesnotexist", headers=H_CLIENT).status_code == 404


def test_rate_limit(tmp_path):
    from fastapi.testclient import TestClient
    from ai_api.main import create_app
    from ai_api.settings import ApiSettings
    from tests.api.conftest import CLIENT
    s = ApiSettings(env="development", data_dir=str(tmp_path), ai_api_keys=CLIENT, rate_limit_per_minute=3, log_json=False)
    with TestClient(create_app(s)) as c:
        codes = [c.post("/v1/forms/validate", headers=H_CLIENT, json={}).status_code for _ in range(5)]
    assert 429 in codes


def test_production_refuses_unsafe_config(tmp_path):
    import pytest
    from ai_api.main import create_app
    from ai_api.settings import ApiSettings
    with pytest.raises(RuntimeError):
        create_app(ApiSettings(env="production", data_dir=str(tmp_path), ai_api_keys=""))


def test_document_with_caller_id_and_conflict(client):
    r = client.post("/v1/documents", headers=H_ADMIN, data={"documentId": "doc_abc123"}, files={"file": ("p.txt", b"Visit window is 7 days.")})
    assert r.status_code == 202 and r.json()["id"] == "doc_abc123"
    dup = client.post("/v1/documents", headers=H_ADMIN, data={"documentId": "doc_abc123"}, files={"file": ("p.txt", b"x")})
    assert dup.status_code == 409
    assert client.get("/v1/documents/bad", headers=H_CLIENT).status_code == 422


def test_annotate_marks_results(client):
    conv = client.post("/v1/convert/proctth", headers=H_CLIENT, json={"proctthForm": FORM}).json()
    body = {"form": conv["form"], "submission": {"id": "s1", "formId": conv["form"]["id"], "formVersionTitle": "v1", "customerId": "c", "answers": [], "status": "submitted",
                                                 "createdAt": "2026-12-07T00:00:00Z"}, "results": []}
    r = client.post("/v1/check/annotate", headers=H_CLIENT, json=body)
    assert r.status_code == 200, r.text
    assert r.json()["results"] == []


def test_upload_content_must_match_its_extension(client):
    r = client.post("/v1/documents", headers=H_ADMIN, files={"file": ("p.pdf", b"MZ\x90\x00 this is not a pdf")})
    assert r.status_code == 415 and r.json()["error"]["code"] == "content_mismatch"
    assert client.post("/v1/documents", headers=H_ADMIN, files={"file": ("p.txt", b"abc\x00def")}).status_code == 415


def test_chunk_inspection_and_reindex_need_an_existing_document(client):
    assert client.get("/v1/documents/nope/chunks", headers=H_CLIENT).status_code == 404
    assert client.post("/v1/documents/nope/reindex", headers=H_ADMIN).status_code == 404
    assert client.post("/v1/documents/nope/supersede", headers=H_ADMIN).status_code == 404


def test_suggest_form_without_a_protocol_returns_no_hints(client):
    import json
    from pathlib import Path
    form = json.loads((Path(__file__).parent.parent / "fixtures" / "form.json").read_text())
    r = client.post("/v1/suggest/form", headers=H_CLIENT, json={"form": form})
    assert r.status_code == 200
    body = r.json()
    assert body["suggestions"] and all(s["status"] == "NONE" for s in body["suggestions"]) and body["counts"] == {"NONE": len(body["suggestions"])}


def test_activity_endpoint_counts_only_real_work(client):
    r = client.get("/v1/activity", headers=H_ADMIN)
    assert r.status_code == 200 and {"idleSeconds", "busy", "inFlight", "queued"} <= set(r.json())
    client.get("/health")
    assert client.get("/v1/activity", headers=H_ADMIN).json()["inFlight"] == 0
    assert client.get("/v1/activity", headers=H_CLIENT).status_code == 403          # admin only


def test_field_level_check_with_an_unknown_field_is_a_clear_422(client):
    r = client.post("/v1/check/proctth", headers=H_CLIENT, json={"proctthForm": FORM, "fieldId": "no-such-field"})
    assert r.status_code == 422 and r.json()["error"]["code"] == "field_not_checkable"


def test_suggest_from_the_proctth_template_always_gives_form_hints_even_without_a_protocol(client):
    r = client.post("/v1/suggest/proctth", headers=H_CLIENT, json={"proctthForm": FORM})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["suggestions"] and not any(s["status"] == "UNAVAILABLE" for s in body["suggestions"])
    hints = [s for s in body["suggestions"] if s["status"] == "SUGGESTED"]
    assert hints and all(s["source"] == "form" for s in hints)                          # no protocol selected: only the form's own setup speaks
    one = next(iter(body["byFieldId"]))
    r2 = client.post("/v1/suggest/proctth", headers=H_CLIENT, json={"proctthForm": FORM, "fieldId": one})
    assert r2.status_code == 200 and list(r2.json()["byFieldId"]) == [one]              # field-level: only that field
    assert client.post("/v1/suggest/proctth", headers=H_CLIENT, json={"proctthForm": FORM, "fieldId": "nope"}).status_code == 422
