"""
Minimal, dependency-free BM25 (Okapi BM25) over a fixed corpus of chunks.

Kept pure-Python rather than pulling in rank_bm25 or similar: this project's
whole point is running fully local with a small, auditable dependency set,
and BM25 itself is ~30 lines of arithmetic — not worth a package for that.
"""

import math
import re
from collections import Counter

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Only words that carry no meaning for matching. Deliberately NOT removed: "not", "no", "must",
# "less", "least", "than", "within", "before", "after", "only" - they change what a rule says.
_STOPWORDS = frozenset(
    "a an the of and or to in on for is are was were be been being with by as at that this these those "
    "it its from per into if then so such which who whom there their".split()
)

# Longest first, so "ations" wins over "ation" over "s".
_SUFFIXES = ("ations", "ation", "ments", "ment", "ings", "ing", "ative", "ively", "ers", "er", "ed", "es", "ly", "s")


def _stem(tok: str) -> str:
    """Light, dependency-free stemmer so "administered", "administration", "administering" and
    "administer" all meet at one stem. Not linguistically exact (not Porter/Snowball, which still
    split administered/administration); it only has to make related forms collide for matching.
    Tokens with digits (doses, limits, section numbers, codes) are never altered."""
    if len(tok) < 4 or any(c.isdigit() for c in tok):
        return tok
    for suf in _SUFFIXES:
        if len(tok) >= 5 and tok.endswith(suf) and len(tok) - len(suf) >= 3:
            tok = tok[: -len(suf)]
            break
    if len(tok) >= 7 and tok.endswith("r"):   # administr(ation) / administer(ed) -> administ
        tok = tok[:-1]
    if len(tok) >= 4 and tok.endswith("e"):   # dose / doses / dosing -> dos
        tok = tok[:-1]
    return tok


def _tokenize(text: str) -> list[str]:
    return [_stem(t) for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


class BM25Index:
    """
    Built fresh per retrieval call over just the chunks scoped to the
    question's selected knowledge-base documents — these corpora are small
    (a handful of protocol PDFs' worth of chunks), so there's no need to
    persist an index; rebuilding is cheap and always fresh.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self._doc_tokens: list[list[str]] = []
        self._doc_freqs: list[Counter] = []
        self._avg_len = 0.0
        self._df: Counter = Counter()
        self._n = 0

    def index(self, texts: list[str]) -> None:
        self._doc_tokens = [_tokenize(t) for t in texts]
        self._doc_freqs = [Counter(toks) for toks in self._doc_tokens]
        self._n = len(texts)
        self._avg_len = (sum(len(t) for t in self._doc_tokens) / self._n) if self._n else 0.0
        self._df = Counter()
        for toks in self._doc_tokens:
            for term in set(toks):
                self._df[term] += 1

    def _idf(self, term: str) -> float:
        df = self._df.get(term, 0)
        # Standard BM25 idf with +1 smoothing so unseen terms don't go negative.
        return math.log(1 + (self._n - df + 0.5) / (df + 0.5))

    def scores(self, query: str) -> list[float]:
        if self._n == 0:
            return []
        q_terms = _tokenize(query)
        out = [0.0] * self._n
        for i, freqs in enumerate(self._doc_freqs):
            doc_len = len(self._doc_tokens[i])
            len_norm = 1 - self.b + self.b * (doc_len / self._avg_len if self._avg_len else 1)
            score = 0.0
            for term in q_terms:
                f = freqs.get(term)
                if not f:
                    continue
                idf = self._idf(term)
                score += idf * (f * (self.k1 + 1)) / (f + self.k1 * len_norm)
            out[i] = score
        return out

    def top_k(self, query: str, k: int) -> list[tuple[int, float]]:
        scores = self.scores(query)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [(i, scores[i]) for i in ranked[:k] if scores[i] > 0]
