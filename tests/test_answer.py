"""回答づくりのテスト。Gemini APIの代わりに、手元の小さなサーバーが返事をする。"""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from rag.answer import Answerer, AnswerError, verify
from rag.pdf_parser import parse_folder
from rag.search import DOCS, WORD, Hit, SearchEngine

APP = str(Path(__file__).resolve().parent.parent / "app.py")
QUOTE = "東京23区、大阪市 13,000円"


@pytest.fixture(scope="module")
def hits():
    articles = [a for a in parse_folder(DOCS) if a.doc == "出張旅費規程" and a.number in (13, 14)]
    return [Hit(a, a.clauses[0], 0.9) for a in articles]


def reply(answer="上限は1泊13,000円です。", quote=QUOTE, id=1, found=True):
    return {"found": found, "answer": answer, "quotes": [{"id": id, "text": quote}]}


def test_quote_in_article_is_accepted(hits):
    a = verify(reply(), "大阪の宿泊費は？", hits)
    assert a.found and [c.number for c in a.evidence[0].clauses] == [1]
    assert a.unchecked_numbers == []


@pytest.mark.parametrize("quote", ["東京23区、大阪市 15,000円", "13,000円", "", "社員旅行の費用は会社が負担する。"])
def test_false_quote_is_rejected(hits, quote):
    a = verify(reply(quote=quote), "大阪の宿泊費は？", hits)
    assert not a.found and a.rejected


def test_quote_from_wrong_article_is_rejected(hits):
    assert not verify(reply(id=2), "大阪の宿泊費は？", hits).found
    assert not verify(reply(id=9), "大阪の宿泊費は？", hits).found


def test_number_and_wrapped_line_in_quote(hits):
    quote = "2. 学会や催事などで上限内の宿が取れないときは、予約する前に所属長の承認を受け、上限を超える実費の支給を受けることができる。"
    a = verify(reply("所属長の承認があれば可能です。", quote), "上限を超えてもいい？", hits)
    assert [c.number for c in a.evidence[0].clauses] == [2]


def test_unknown_number_is_reported(hits):
    a = verify(reply("2泊なら26,000円です。"), "大阪に2泊したら？", hits)
    assert a.unchecked_numbers == ["26000"]


def test_no_answer(hits):
    a = verify({"found": False, "answer": "", "quotes": []}, "社員旅行は？", hits)
    assert not a.found and not a.rejected


@pytest.fixture
def server(monkeypatch):
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(k, raising=False)

    class Handler(BaseHTTPRequestHandler):
        requests, replies, status = [], [], 200

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            Handler.requests.append((self.path, body))
            text = Handler.replies.pop(0) if Handler.replies else "{}"
            data = {"candidates": [{"content": {"role": "model", "parts": [{"text": text}]},
                                    "finishReason": "STOP"}]}
            if Handler.status != 200:
                data = {"error": {"code": Handler.status, "message": "bad", "status": "X"}}
            raw = json.dumps(data).encode()
            self.send_response(Handler.status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *a):
            pass

    s = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    Handler.url = f"http://127.0.0.1:{s.server_port}"
    yield Handler
    s.shutdown()


def test_request_and_answer(server, hits):
    server.replies = [json.dumps(reply())]
    a = Answerer("test-key", base_url=server.url).answer("大阪の宿泊費は？", hits)
    path, body = server.requests[-1]
    assert a.found and "gemini-3.5-flash-lite:generateContent" in path
    prompt = body["contents"][0]["parts"][0]["text"]
    assert "[1] 出張旅費規程" in prompt and "<質問>\n大阪の宿泊費は？" in prompt
    assert body["generationConfig"]["responseMimeType"] == "application/json"
    assert "一字も変えずに" in body["systemInstruction"]["parts"][0]["text"]


def test_errors_become_answer_error(server, hits):
    server.replies = ["これはJSONではない"]
    with pytest.raises(AnswerError):
        Answerer("k", base_url=server.url).answer("質問", hits)
    server.status = 400
    with pytest.raises(AnswerError):
        Answerer("k", base_url=server.url).answer("質問", hits)


@pytest.fixture
def app(server, monkeypatch):
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    class WordOnly(SearchEngine):
        def search(self, query, method=WORD, top=3, docs=None):
            return super().search(query, WORD, top, docs)

    st.cache_resource.clear()
    monkeypatch.setattr(SearchEngine, "load", classmethod(lambda c: WordOnly(parse_folder(DOCS))))
    monkeypatch.setattr(Answerer, "load", classmethod(lambda c, key="": c("k", base_url=server.url)))
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    return at


def texts(app):
    return "\n".join(m.value for m in app.markdown)


def test_screen_shows_answer_then_follow_up(app, server):
    server.replies = [json.dumps(reply())]
    app.chat_input[0].set_value("東京23区の宿泊費の上限").run()
    assert not app.exception and "13,000円です" in texts(app) and "**根拠**" in texts(app)
    server.replies = [json.dumps({"question": "社員旅行はありますか？"}),
                      json.dumps({"found": False, "answer": "", "quotes": []})]
    app.chat_input[0].set_value("じゃあ社員旅行は？").run()
    assert not app.exception and "記載は見つかりませんでした" in texts(app)
    assert any("として調べました" in c.value for c in app.caption)
    assert any("あと8回" in c.value for c in app.sidebar.caption)


def test_screen_falls_back_on_error(app, server):
    server.status = 400
    app.chat_input[0].set_value("宿泊費の上限").run()
    assert not app.exception and "第13条（宿泊費）" in texts(app)
    assert any("受け取れなかった" in c.value for c in app.caption)


def test_text_mode_and_limit_do_not_call_api(app, server):
    before = len(server.requests)
    app.sidebar.radio[0].set_value("原文だけを表示").run()
    app.chat_input[0].set_value("宿泊費の上限").run()
    app.sidebar.radio[0].set_value("AIが答える").run()
    app.session_state["used"] = 10
    app.run()
    app.chat_input[0].set_value("日当はいくら").run()
    assert not app.exception and len(server.requests) == before


def test_broken_settings_are_explained(tmp_path, monkeypatch):
    import rag.answer as m
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(m, "ROOT", tmp_path)
    (tmp_path / ".streamlit").mkdir()
    f = tmp_path / ".streamlit" / "secrets.toml"
    f.write_text("GEMINI_API_KEY = abc", encoding="utf-8")
    with pytest.raises(SystemExit, match="半角") as e:
        m.load_setting("GEMINI_API_KEY")
    assert "abc" not in str(e.value)
    f.write_text('GEMINI_API_KEY = "abc"', encoding="utf-8")
    assert m.load_setting("GEMINI_API_KEY") == "abc"


def test_key_added_later_takes_effect(server, monkeypatch):
    """公開中にキーを設定したら、再起動しなくてもAIの回答が使える。"""
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    import rag.answer as m
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(m, "ROOT", Path("/no-such-folder"))
    st.cache_resource.clear()
    monkeypatch.setattr(SearchEngine, "load", classmethod(lambda c: SearchEngine(parse_folder(DOCS))))
    at = AppTest.from_file(APP, default_timeout=30)
    at.secrets["OTHER"] = "x"
    at.run()
    assert not at.exception and len(at.sidebar.radio) == 0
    at.secrets["GEMINI_API_KEY"] = "abc"
    at.run()
    assert not at.exception and len(at.sidebar.radio) == 1
