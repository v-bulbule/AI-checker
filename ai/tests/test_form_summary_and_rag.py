"""Whole-form summary is sent with every check, and hybrid RAG (dense + BM25 + RRF) works as documented."""
import asyncio

import pytest

from ai_service.rag import knowledge_base as rag
from ai_service.rag.knowledge_base import KnowledgeBase
from ai_service.rag.bm25 import BM25Index
from ai_service.contracts import VectorChunk
from ai_service.checker import ai_checker as ac
from tests.support import FakeHost
from tests.test_ai_checker_merge import DIARY, WEIGHT, LLM, build


# ---------------------------------------------------------------- BM25
def test_bm25_ranks_exact_term_first():
    idx = BM25Index()
    idx.index(["general safety reporting of adverse events",
               "prednisone must not exceed 20 mg/day at baseline",
               "visit windows are plus or minus three days"])
    assert idx.top_k("prednisone 20 mg", 3)[0][0] == 1
    assert idx.top_k("zzzunknown", 3) == []          # no overlap -> no hit, not a random chunk


# ---------------------------------------------------------------- hybrid retrieval
def _chunk(i, text):
    return VectorChunk(id=f"c{i}", document_id="D1", document_name="Protocol", page=i, text=text, embedding=[0.0])


class FakeStore:
    def __init__(self, chunks, dense_order): self.chunks, self.dense_order = chunks, dense_order
    def list_by_document_ids(self, ids): return self.chunks
    def similarity_search(self, emb, k, ids):
        by = {c.id: c for c in self.chunks}
        return [(by[i], 1.0) for i in self.dense_order][:k]


class FakeEmbedder:
    async def embed_query(self, q): return [0.0]


@pytest.fixture
def patched(monkeypatch):
    monkeypatch.setattr(rag, "get_embedding_provider", lambda: FakeEmbedder())
    return monkeypatch


def test_bm25_rescues_exact_term_that_dense_search_misses(patched):
    chunks = [_chunk(i, t) for i, t in enumerate([
        "overview of the study design and objectives",
        "general inclusion criteria for adults",
        "ANC must be at least 1500 cells per mm3 at screening",
    ])]
    kb = KnowledgeBase(store=FakeStore(chunks, dense_order=["c0", "c1"]))   # dense never returns c2
    ctx, ev = asyncio.run(kb.retrieve("ANC 1500 cells", ["D1"], top_k=2))
    assert any(e.page == 2 for e in ev) and "1500 cells" in ctx


def test_chunk_found_by_both_signals_ranks_first(patched):
    chunks = [_chunk(i, t) for i, t in enumerate([
        "hemoglobin must be at least 9.0 g/dL",
        "platelets must be at least 100000",
        "hemoglobin sampling schedule",
    ])]
    kb = KnowledgeBase(store=FakeStore(chunks, dense_order=["c1", "c0", "c2"]))
    _, ev = asyncio.run(kb.retrieve("hemoglobin 9.0 g/dL", ["D1"], top_k=3))
    assert ev[0].page == 0            # dense rank 2 + BM25 rank 1 beats dense rank 1 + no BM25


def test_retrieval_is_scoped_to_selected_documents(patched):
    kb = KnowledgeBase(store=FakeStore([], []))
    assert asyncio.run(kb.retrieve("anything", ["D1"])) == ("", [])
    assert asyncio.run(kb.retrieve("anything", [])) == ("", [])


# ---------------------------------------------------------------- form summary
@pytest.fixture
def env(monkeypatch):
    llm = LLM()
    seen = {}
    orig = llm.chat_structured

    async def spy(messages, *a, **k):
        seen["system"], seen["user"] = messages[0].content, messages[1].content
        return await orig(messages, *a, **k)
    llm.chat_structured = spy
    monkeypatch.setattr(ac, "get_llm_provider", lambda: llm)
    return llm, monkeypatch, seen


def test_summary_describes_whole_form_and_marks_this_field():
    form, sub, qid = build(DIARY, ai={"prompt": "x"}, value="Yes")
    text = ac._form_summary_block(next(q for s in form.sections for q in s.questions if q.id == qid), form, sub)
    assert f'Form: "{form.title}"' in text and 'Section "Section 1"' in text
    assert text.count("THIS FIELD") == 1
    assert len(text) <= ac.settings.ai_check_form_summary_max_chars


def test_summary_lists_blank_required_fields_and_not_values():
    form, sub, qid = build(DIARY, value="Yes")
    other = next(q for s in form.sections for q in s.questions if q.id != qid)
    other.required = True
    sub.answers = [a for a in sub.answers if a.question_id != other.id]
    q = next(q for s in form.sections for q in s.questions if q.id == qid)
    text = ac._form_summary_block(q, form, sub)
    assert "Required fields still NOT ANSWERED" in text and other.title in text
    assert "felt fine" not in text                      # values stay in the OTHER ANSWERS block only


def test_summary_respects_the_size_cap(monkeypatch):
    form, sub, qid = build(DIARY, value="Yes")
    q = next(q for s in form.sections for q in s.questions if q.id == qid)
    monkeypatch.setattr(ac.settings, "ai_check_form_summary_max_chars", 200)
    text = ac._form_summary_block(q, form, sub)
    assert len(text) <= 200 and "THIS FIELD" in text


def test_summary_can_be_switched_off(monkeypatch):
    form, sub, qid = build(DIARY, value="x")
    q = next(q for s in form.sections for q in s.questions if q.id == qid)
    monkeypatch.setattr(ac.settings, "ai_check_form_summary", False)
    assert ac._form_summary_block(q, form, sub) == ""


def test_model_receives_the_form_summary(env):
    llm, mp, seen = env
    form, sub, qid = build(DIARY, ai={"prompt": "Describe any discomfort factually."}, value="Yes")
    asyncio.run(ac.run_ai_check(form, sub, qid, host=FakeHost()))
    assert "FORM SUMMARY" in seen["user"] and f'Form: "{form.title}"' in seen["user"]
    assert "OTHER ANSWERS IN THIS SAME SUBMISSION" in seen["user"]
    assert "FORM SUMMARY describes the whole form" in seen["system"]


def test_retrieval_query_carries_form_and_section(env):
    llm, mp, seen = env
    got = {}

    async def fake_retrieve(query, ids, top_k=4, max_chars=2000):
        got["q"] = query
        return "[Source 1] Document: P\nA rule.", []
    form, sub, qid = build(DIARY, ai={"prompt": "Check.", "knowledgeBaseIds": ["D1"]}, value="Yes")
    asyncio.run(ac.run_ai_check(form, sub, qid, host=FakeHost(retrieve=lambda q, ids, k: fake_retrieve(q, ids, k))))
    assert form.title in got["q"] and "Section 1" in got["q"] and "Yes" in got["q"]


# ---------------------------------------------------------------- BM25 stemming / stopwords
def test_related_word_forms_share_a_stem():
    from ai_service.rag.bm25 import _stem
    for group in (["administered", "administration", "administering", "administer"],
                  ["dose", "doses", "dosing", "dosed"],
                  ["randomized", "randomization"], ["discontinued", "discontinuation"],
                  ["hospitalized", "hospitalization"], ["measured", "measurements"]):
        assert len({_stem(w) for w in group}) == 1, group


def test_numbers_units_and_rule_words_are_kept():
    from ai_service.rag.bm25 import _tokenize
    toks = _tokenize("The dose must be NOT less than 20 mg and 1500 cells")
    assert {"must", "not", "less", "20", "mg", "1500"} <= set(toks)
    assert "the" not in toks and "and" not in toks
    assert "prednisone" != "prednisolone" and _tokenize("prednisone") != _tokenize("prednisolone")


def test_bm25_matches_administered_to_administration():
    idx = BM25Index()
    idx.index(["study drug administration must occur within the visit window", "unrelated safety text"])
    assert idx.top_k("drug was administered", 2)[0][0] == 0
