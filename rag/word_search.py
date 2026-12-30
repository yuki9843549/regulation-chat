"""単語での検索（BM25）。辞書を使わず、2文字ずつに区切って比べる。"""
import math
import re
import unicodedata
from collections import Counter

import numpy as np

# ひらがなだけの2文字（「です」「には」など）は、手がかりにならないので除く
HIRAGANA = re.compile(r"^[ぁ-んー]+$")


def tokenize(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    tokens = []
    for run in re.findall(r"[a-z]+|\d+|[ぁ-んァ-ヶー一-龠々]+", text):
        if run[0].isascii():
            tokens.append(run)
        else:
            tokens += [
                g for g in (run[i:i + 2] for i in range(len(run) - 1))
                if not HIRAGANA.match(g)
            ]
    return tokens


class WordSearch:
    def __init__(self, texts: list[str], k1: float = 1.2, b: float = 0.75):
        self.docs = [Counter(tokenize(t)) for t in texts]
        length = np.array([sum(d.values()) for d in self.docs], dtype=float)
        self.norm = k1 * (1 - b + b * length / length.mean())
        self.k1 = k1
        df = Counter(t for d in self.docs for t in d)
        n = len(texts)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def scores(self, query: str) -> np.ndarray:
        result = np.zeros(len(self.docs))
        for token in set(tokenize(query)) & self.idf.keys():
            tf = np.array([d[token] for d in self.docs], dtype=float)
            result += self.idf[token] * tf * (self.k1 + 1) / (tf + self.norm)
        return result
