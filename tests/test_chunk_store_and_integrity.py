"""Chunks live apart from the uploaded file (one file per document); verdicts/rejections that travel through the caller are signed."""
import json
from types import SimpleNamespace

from ai_api.integrity import sign_rejection, sign_result, verify_rejection, verify_result
from ai_api.storage import JsonVectorStore
from ai_service.contracts import VectorChunk


def _chunk(i, doc, text="t"):
    return VectorChunk(id=i, document_id=doc, document_name=f"{doc}.pdf", page=1, section=None, text=text, embedding=[1.0, 0.0],
                       document_sha256="s", document_version="2.0", protocol_number="X-1")


def test_each_document_has_its_own_chunk_file_and_delete_touches_only_it(tmp_path):
    s = JsonVectorStore(tmp_path)
    s.upsert([_chunk("a1", "A"), _chunk("a2", "A"), _chunk("b1", "B")])
    assert sorted(p.name for p in (tmp_path / "chunks").glob("*.json")) == ["A.json", "B.json"]
    s.delete_by_document_id("A")
    assert [c.id for c in s.list_by_document_ids(["A", "B"])] == ["b1"]
    assert (tmp_path / "chunks" / "B.json").exists() and not (tmp_path / "chunks" / "A.json").exists()


def test_a_second_store_instance_sees_what_another_worker_wrote(tmp_path):
    a, b = JsonVectorStore(tmp_path), JsonVectorStore(tmp_path)
    a.upsert([_chunk("a1", "A")])
    assert [c.id for c in b.list_by_document_ids(["A"])] == ["a1"]
    b.upsert([_chunk("a2", "A")])                                   # merged, never overwritten
    assert sorted(c.id for c in a.list_by_document_ids(["A"])) == ["a1", "a2"]


def test_legacy_single_file_store_is_split_once(tmp_path):
    legacy = tmp_path / "vectorstore" / "chunks.json"
    legacy.parent.mkdir(parents=True)
    legacy.write_text(json.dumps([_chunk("a1", "A").model_dump(), _chunk("b1", "B").model_dump()]))
    s = JsonVectorStore(tmp_path)
    assert sorted(c.id for c in s.list_by_document_ids()) == ["a1", "b1"] and not legacy.exists()


def test_result_and_rejection_signatures_detect_tampering():
    r = SimpleNamespace(id="1", submission_id="s", question_id="q", verdict="PASS", status="NO_ISSUE", entered_value_hash="h", reason="ok", model="m", integrity=None)
    r.integrity = sign_result("k" * 32, r)
    assert verify_result("k" * 32, r)
    r.verdict = "PASS"; r.reason = "forged"
    assert not verify_result("k" * 32, r)
    assert not verify_result("other-key" * 4, SimpleNamespace(**{**r.__dict__, "reason": "ok"}))
    rej = SimpleNamespace(question_id="q", value_hash="h", context_fingerprint="c", signature=None)
    assert not verify_rejection("k" * 32, rej)                       # unsigned
    rej.signature = sign_rejection("k" * 32, rej)
    assert verify_rejection("k" * 32, rej)
