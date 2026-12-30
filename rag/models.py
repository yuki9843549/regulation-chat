"""Hugging Faceの学習済みモデルを、ONNX RuntimeでCPUだけで動かす。"""
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

EMBED_TOKENIZER_REPO = "cl-nagoya/ruri-v3-30m"              # Apache 2.0
EMBED_MODEL_REPO = "onnx-community/ruri-v3-30m-ONNX"        # 上のモデルのONNX版
RERANK_REPO = "hotchpotch/japanese-reranker-xsmall-v2"      # MIT

QUERY_PREFIX = "検索クエリ: "
DOCUMENT_PREFIX = "検索文書: "
PAD_ID = 3
MAX_TOKENS = 512


class _OnnxModel:
    def __init__(self, model_path, tokenizer_path):
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(MAX_TOKENS)
        self.session = ort.InferenceSession(
            str(model_path), providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.session.get_inputs()}
        self.outputs = [o.name for o in self.session.get_outputs()]

    def _run(self, texts):
        encoded = self.tokenizer.encode_batch(texts)
        width = max(len(e.ids) for e in encoded)
        ids = np.full((len(encoded), width), PAD_ID, dtype=np.int64)
        mask = np.zeros((len(encoded), width), dtype=np.int64)
        for row, e in enumerate(encoded):
            ids[row, :len(e.ids)] = e.ids
            mask[row, :len(e.ids)] = 1
        feed = {"input_ids": ids, "attention_mask": mask,
                "token_type_ids": np.zeros_like(ids)}
        feed = {k: v for k, v in feed.items() if k in self.inputs}
        return dict(zip(self.outputs, self.session.run(None, feed))), mask


class Embedder(_OnnxModel):
    """文章を、意味を表す256個の数字に変える。"""

    @classmethod
    def load(cls):
        return cls(hf_hub_download(EMBED_MODEL_REPO, "onnx/model.onnx"),
                   hf_hub_download(EMBED_TOKENIZER_REPO, "tokenizer.json"))

    def encode(self, texts, batch: int = 16) -> np.ndarray:
        result = []
        for i in range(0, len(texts), batch):
            out, mask = self._run(texts[i:i + batch])
            hidden = next(v for v in out.values() if v.ndim == 3)
            m = mask[:, :, None].astype(np.float32)
            result.append((hidden * m).sum(axis=1) / m.sum(axis=1))
        vectors = np.concatenate(result).astype(np.float32)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def encode_query(self, text: str) -> np.ndarray:
        return self.encode([QUERY_PREFIX + text])[0]

    def encode_documents(self, texts) -> np.ndarray:
        return self.encode([DOCUMENT_PREFIX + t for t in texts])


class Reranker(_OnnxModel):
    """質問と条文を一緒に読み、関連の強さを0〜1で返す。"""

    @classmethod
    def load(cls):
        return cls(hf_hub_download(RERANK_REPO, "onnx/model.onnx"),
                   hf_hub_download(RERANK_REPO, "tokenizer.json"))

    def scores(self, query: str, texts, batch: int = 8) -> np.ndarray:
        result = []
        for i in range(0, len(texts), batch):
            out, _ = self._run([(query, t) for t in texts[i:i + batch]])
            result.append(next(iter(out.values())).reshape(-1))
        return 1 / (1 + np.exp(-np.concatenate(result)))
