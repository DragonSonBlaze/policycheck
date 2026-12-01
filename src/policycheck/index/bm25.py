"""V2 sparse index: Okapi BM25 written out in full (no dependency), one index per policy over its clauses.

score(q, d) = sum over unique query terms t in q that occur in d of
    idf(t) * tf(t, d) * (k1 + 1) / (tf(t, d) + k1 * (1 - b + b * |d| / avgdl))
idf(t) = ln((N - df(t) + 0.5) / (df(t) + 0.5) + 1)
N is the number of documents, df(t) the number of documents containing t, |d| the token count of d, avgdl the mean
|d| over the index. Documents with no query term score 0 and are not returned.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Sequence

from policycheck.index.tokenize import tokenize


class BM25Index:
    """BM25 over (doc_id, text) pairs. Texts are tokenized with the shared tokenizer at build time."""

    def __init__(self, docs: Iterable[tuple[str, str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_ids: list[str] = []
        self._tf: list[Counter[str]] = []
        self._len: list[int] = []
        postings: dict[str, list[int]] = {}
        for doc_id, text in docs:
            index = len(self.doc_ids)
            counts = Counter(tokenize(text))
            self.doc_ids.append(doc_id)
            self._tf.append(counts)
            self._len.append(sum(counts.values()))
            for term in counts:
                postings.setdefault(term, []).append(index)
        self._postings = postings
        n = len(self.doc_ids)
        self.avgdl = (sum(self._len) / n) if n else 0.0
        self.idf: dict[str, float] = {
            term: math.log((n - len(docs_with) + 0.5) / (len(docs_with) + 0.5) + 1)
            for term, docs_with in postings.items()
        }

    def __len__(self) -> int:
        return len(self.doc_ids)

    def _norm(self, index: int) -> float:
        if self.avgdl == 0:
            return 1.0
        return 1 - self.b + self.b * self._len[index] / self.avgdl

    def score(self, query_tokens: Sequence[str]) -> list[tuple[str, float]]:
        """(doc_id, score) for every document sharing a query term, best first (ties by doc_id)."""
        totals: dict[int, float] = {}
        for term in set(query_tokens):
            if term not in self._postings:
                continue
            weight = self.idf[term]
            for index in self._postings[term]:
                tf = self._tf[index][term]
                part = tf * (self.k1 + 1) / (tf + self.k1 * self._norm(index))
                totals[index] = totals.get(index, 0.0) + weight * part
        ranked = sorted(totals.items(), key=lambda item: (-item[1], self.doc_ids[item[0]]))
        return [(self.doc_ids[index], value) for index, value in ranked]

    def top(self, query: str, k: int) -> list[tuple[str, float]]:
        """The k best documents for a raw query string (tokenized with the shared tokenizer)."""
        return self.score(tokenize(query))[:k]

    def matched_terms(self, query_tokens: Sequence[str], doc_id: str) -> list[str]:
        """Unique query terms that occur in one document, in query order (for debugging output)."""
        index = self.doc_ids.index(doc_id)
        seen: dict[str, None] = {}
        for term in query_tokens:
            if term in self._tf[index]:
                seen.setdefault(term, None)
        return list(seen)
