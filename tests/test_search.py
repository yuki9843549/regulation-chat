"""PDFの読み取りと検索のテスト。モデルは、小さな仮のモデルで代用する。"""
import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper
from tokenizers import Regex, Tokenizer, models, pre_tokenizers, processors

from rag.models import Embedder, Reranker
from rag.pdf_parser import parse_folder
from rag.search import DOCS, METHODS, WORD, SearchEngine
from rag.word_search import tokenize


@pytest.fixture(scope="module")
def articles():
    return parse_folder(DOCS)


def find(articles, doc, number):
    return next(a for a in articles if a.doc == doc and a.number == number)


def test_all_articles_are_read(articles):
    count = {}
    for a in articles:
        count.setdefault(a.doc, []).append(a.number)
    assert count == {"就業規則": list(range(1, 41)),
                     "経費精算規程": list(range(1, 24)),
                     "出張旅費規程": list(range(1, 21))}


def test_text_matches_source(articles):
    """PDFから読んだ文章が、元の原稿とすべて一致する（改行と表の区切りは除く）。"""
    import re
    clean = lambda s: re.sub(r"[\s|]", "", s)
    source = {}
    for path in sorted((DOCS.parent / "docs_src").glob("*.md")):
        doc, key = path.stem.split("_", 1)[1], None
        for line in path.read_text(encoding="utf-8").splitlines():
            if m := re.match(r"## 第(\d+)条", line):
                key = doc, int(m[1])
                source[key] = ""
            elif line.startswith("# "):
                key = None
            elif key:
                source[key] += line
    assert {(a.doc, a.number): clean(a.text) for a in articles} == \
           {k: clean(v) for k, v in source.items()}


def test_wrapped_lines_and_tables(articles):
    a = find(articles, "出張旅費規程", 13)
    assert [c.number for c in a.clauses] == [1, 2, 3, 4]
    assert "上限を超える実費" in a.clauses[1].text
    assert "\n東京23区、大阪市 13,000円\n" in a.clauses[0].text


def test_tokenize():
    assert tokenize("10,000円まで") == ["10000"] or "10000" in tokenize("10,000円まで")
    assert "です" not in tokenize("いくらですか")


def test_word_search(articles):
    hits = SearchEngine(articles).search("宿泊費の上限", WORD)
    assert (hits[0].article.doc, hits[0].article.number) == ("出張旅費規程", 13)


def make_models(folder):
    """文字を数字に置き換えるだけの、仮のモデルを作る。"""
    chars = sorted({c for a in parse_folder(DOCS) for c in a.heading + a.text})
    vocab = {"<unk>": 0, "<s>": 1, "</s>": 2, "<pad>": 3}
    vocab |= {c: i + 4 for i, c in enumerate(chars) if c not in vocab}
    t = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    t.pre_tokenizer = pre_tokenizers.Split(Regex("."), "isolated")
    t.post_processor = processors.TemplateProcessing(
        single="<s> $A </s>", pair="<s> $A </s> <s> $B </s>",
        special_tokens=[("<s>", 1), ("</s>", 2)])
    t.save(str(folder / "tokenizer.json"))
    table = np.random.default_rng(0).normal(size=(len(vocab), 256)).astype(np.float32)
    table[:4] = 0
    ids = helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["b", "n"])
    mask = helper.make_tensor_value_info("attention_mask", TensorProto.INT64, ["b", "n"])
    init = [onnx.numpy_helper.from_array(table, "table"),
            onnx.numpy_helper.from_array(np.array([1, 2]), "axes")]
    hidden = helper.make_node("Gather", ["table", "input_ids"], ["last_hidden_state"])
    out3 = helper.make_tensor_value_info("last_hidden_state", TensorProto.FLOAT, ["b", "n", 256])
    logits = helper.make_tensor_value_info("logits", TensorProto.FLOAT, None)
    for name, nodes, out in (
        ("embed.onnx", [hidden], out3),
        ("rerank.onnx", [hidden, helper.make_node(
            "ReduceMean", ["last_hidden_state", "axes"], ["logits"], keepdims=0)], logits)):
        g = helper.make_graph(nodes, "g", [ids, mask], [out], init)
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 18)], ir_version=9)
        onnx.save(m, folder / name)


@pytest.fixture(scope="module")
def engine(articles, tmp_path_factory):
    folder = tmp_path_factory.mktemp("models")
    make_models(folder)
    tok = folder / "tokenizer.json"
    return SearchEngine(articles, Embedder(folder / "embed.onnx", tok),
                        Reranker(folder / "rerank.onnx", tok), folder / "index.npz")


def test_padding_does_not_change_vectors(engine):
    short, long = "有給休暇", "年次有給休暇を取得するときは、3営業日前までに申請する。"
    together = engine.embedder.encode([short, long])
    assert np.allclose(together[0], engine.embedder.encode([short])[0], atol=1e-5)
    assert np.allclose(np.linalg.norm(together, axis=1), 1, atol=1e-5)


@pytest.mark.parametrize("method", METHODS)
def test_every_method_runs(engine, method):
    hits = engine.search("宿泊費の上限はいくらですか", method)
    assert len(hits) == 3
    assert all(a.score >= b.score for a, b in zip(hits, hits[1:]))
    assert all(h.clause in h.article.clauses for h in hits)


@pytest.mark.parametrize("method", METHODS)
def test_filter_by_document(engine, method):
    hits = engine.search("仮払いは何日前までですか", method, docs=["経費精算規程"])
    assert hits and {h.article.doc for h in hits} == {"経費精算規程"}


def test_index_is_reused(engine, articles, tmp_path):
    path = tmp_path / "index.npz"
    first = SearchEngine(articles, engine.embedder, engine.reranker, path)
    saved = path.stat().st_mtime_ns
    second = SearchEngine(articles, engine.embedder, engine.reranker, path)
    assert path.stat().st_mtime_ns == saved
    assert np.array_equal(first.vectors, second.vectors)
