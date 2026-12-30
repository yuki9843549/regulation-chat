"""画面のテスト。モデルの代わりに、単語の検索だけで動かす。"""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from rag.page_image import render
from rag.pdf_parser import parse_folder
from rag.search import DOCS, WORD, SearchEngine

APP = str(Path(__file__).resolve().parent.parent / "app.py")


class WordOnly(SearchEngine):
    def search(self, query, method=WORD, top=3, docs=None):
        return super().search(query, WORD, top, docs)


@pytest.fixture
def app(monkeypatch):
    import streamlit as st
    from rag.answer import Answerer
    st.cache_resource.clear()
    monkeypatch.setattr(Answerer, "load", classmethod(lambda cls, key="": None))
    monkeypatch.setattr(SearchEngine, "load",
                        classmethod(lambda cls: WordOnly(parse_folder(DOCS))))
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    return at


def test_question_shows_article(app):
    app.chat_input[0].set_value("宿泊費の上限").run()
    assert not app.exception
    assert any("出張旅費規程 第13条（宿泊費）" in m.value for m in app.markdown)
    assert len(app.session_state["history"]) == 1


def test_example_button_and_clear(app):
    app.main.button[0].click().run()
    assert not app.exception and len(app.session_state["history"]) == 1
    app.sidebar.button[0].click().run()
    assert not app.exception and app.session_state["history"] == []


def test_document_filter(app):
    app.sidebar.checkbox[0].uncheck().run()
    app.chat_input[0].set_value("有給休暇の申請").run()
    assert {h.article.doc for h in app.session_state["history"][0]["hits"]} <= {"経費精算規程", "出張旅費規程"}


def test_no_document_selected(app):
    for box in list(app.sidebar.checkbox):
        box.uncheck()
    app.run()
    assert app.chat_input[0].disabled and app.info


def test_page_image_is_highlighted():
    a = next(a for a in parse_folder(DOCS) if a.doc == "出張旅費規程" and a.number == 13)
    c = a.clauses[1]
    path = DOCS / a.file
    assert render(path, c.page, c.boxes).tobytes() != render(path, c.page, []).tobytes()
