"""検索の本体。単語・意味・両方＋並べ替えの方式を切り替えられる。"""
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .pdf_parser import Article, Clause, parse_folder
from .word_search import WordSearch

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
INDEX = ROOT / "data" / "index.npz"
CANDIDATES = 10   # 単語・意味の検索から、それぞれ何件を並べ替えに回すか
RRF_K = 60        # 2つの順位を合わせるときの定数（よく使われる値）

WORD, MEANING, BOTH, RERANK = "単語だけ", "意味だけ", "両方", "両方＋並べ替え"
METHODS = [WORD, MEANING, BOTH, RERANK]


@dataclass
class Hit:
    article: Article
    clause: Clause     # 条の中で、質問に最も近い項
    score: float


def _units(articles):
    """意味の検索は項ごとに行う。短い項でも分かるように、条の見出しを付ける。"""
    return [(i, c, f"{a.heading}\n{c.text}")
            for i, a in enumerate(articles) for c in a.clauses]


def _digest(texts) -> str:
    return hashlib.sha256("\0".join(texts).encode()).hexdigest()


def _ranks(scores: np.ndarray) -> np.ndarray:
    ranks = np.empty(len(scores), dtype=int)
    ranks[np.argsort(-scores, kind="stable")] = np.arange(1, len(scores) + 1)
    return ranks


class SearchEngine:
    def __init__(self, articles, embedder=None, reranker=None, index_path=INDEX):
        self.articles = articles
        self.embedder = embedder
        self.reranker = reranker
        self.units = _units(articles)
        self.owner = np.array([u[0] for u in self.units])
        self.full = [f"{a.heading}\n{a.text}" for a in articles]
        self.words = WordSearch(self.full)
        self.vectors = self._load_vectors(index_path) if embedder else None

    @classmethod
    def load(cls):
        from .models import Embedder, Reranker
        return cls(parse_folder(DOCS), Embedder.load(), Reranker.load())

    def _load_vectors(self, path):
        texts = [u[2] for u in self.units]
        digest = _digest(texts)
        if path and Path(path).exists():
            saved = np.load(path)
            if str(saved["digest"]) == digest:
                return saved["vectors"]
        vectors = self.embedder.encode_documents(texts)
        if path:
            Path(path).parent.mkdir(exist_ok=True)
            np.savez_compressed(path, vectors=vectors, digest=digest)
        return vectors

    def _meaning(self, query):
        """項ごとの近さと、条ごとの近さ（その条で最も近い項の値）を返す。"""
        unit = self.vectors @ self.embedder.encode_query(query)
        article = np.full(len(self.articles), -1.0)
        np.maximum.at(article, self.owner, unit)
        return unit, article

    def _best_clause(self, index, unit_scores):
        own = np.flatnonzero(self.owner == index)
        if unit_scores is None:
            return self.units[own[0]][1]
        return self.units[own[np.argmax(unit_scores[own])]][1]

    def search(self, query: str, method: str = RERANK, top: int = 3,
               docs=None) -> list[Hit]:
        """docs に文書名の一覧を渡すと、その文書だけを探す。"""
        unit = None
        allowed = np.array([docs is None or a.doc in docs for a in self.articles])
        if method != MEANING:
            word = np.where(allowed, self.words.scores(query), -np.inf)
        if method != WORD:
            unit, meaning = self._meaning(query)
            meaning = np.where(allowed, meaning, -np.inf)
        if method == WORD:
            scores = np.where(word > 0, word, -np.inf)
        elif method == MEANING:
            scores = meaning
        else:
            wr, mr = _ranks(word), _ranks(meaning)
            word_part = np.where(word > 0, 1 / (RRF_K + wr), 0)
            scores = np.where(allowed, word_part + 1 / (RRF_K + mr), -np.inf)
            if method == RERANK:
                pick = np.flatnonzero(
                    allowed & (((wr <= CANDIDATES) & (word > 0)) | (mr <= CANDIDATES)))
                scores = np.full(len(self.articles), -np.inf)
                if len(pick):
                    scores[pick] = self.reranker.scores(
                        query, [self.full[i] for i in pick])
        order = [i for i in np.argsort(-scores, kind="stable") if np.isfinite(scores[i])]
        return [Hit(self.articles[i], self._best_clause(i, unit), float(scores[i]))
                for i in order[:top]]
