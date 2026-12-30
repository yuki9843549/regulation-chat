"""社内規程チャットの画面。"""
import re
import threading
from datetime import datetime, timedelta, timezone

import streamlit as st

from rag.answer import CONTEXT, Answerer, AnswerError, load_setting
from rag.page_image import render
from rag.search import DOCS, SearchEngine

EXAMPLES = [
    "有給は何日前までに申請すればいいですか？",
    "レシートをなくしたらどうなりますか？",
    "タクシーに乗るとき、事前の承認は必要ですか？",
    "大阪に泊まるときの宿泊費の上限は？",
]
WEAK = 0.05            # 1位の点数がこれより低いときは、注意書きを出す
LIMIT_PERSON = 10      # 1人がAIに質問できる回数（画面を開いている間）
LIMIT_DAY = 100        # 全員で1日にAIに質問できる回数
AI, TEXT = "AIが答える", "原文だけを表示"
JST = timezone(timedelta(hours=9))

st.set_page_config(page_title="社内規程チャット", page_icon="📘", layout="centered")


@st.cache_resource(show_spinner="検索の準備をしています（初回は1分ほどかかります）")
def load_engine():
    return SearchEngine.load()


def api_key():
    """Streamlitの設定（Secrets）からキーを読む。設定がなければ空にする。"""
    try:
        return str(st.secrets.get("GEMINI_API_KEY", "")).strip()
    except FileNotFoundError:
        return load_setting("GEMINI_API_KEY")


@st.cache_resource(show_spinner=False)
def load_answerer(key):
    # キーごとに覚えるので、公開中にキーを入れたり替えたりしても反映される
    return Answerer.load(key)


class Counter:
    """1日の質問数を数える。アプリが再起動すると0に戻る。"""

    def __init__(self):
        self.lock, self.day, self.count = threading.Lock(), None, 0

    def _roll(self):
        today = datetime.now(JST).date()
        if self.day != today:
            self.day, self.count = today, 0

    def left(self):
        with self.lock:
            self._roll()
            return LIMIT_DAY - self.count

    def take(self):
        with self.lock:
            self._roll()
            if self.count >= LIMIT_DAY:
                return False
            self.count += 1
            return True


@st.cache_resource(show_spinner=False)
def load_counter():
    return Counter()


@st.cache_data(show_spinner=False, max_entries=50)
def page_image(file, page, boxes):
    return render(DOCS / file, page, boxes)


def plain(text):
    """Markdownの記号として解釈されないようにする。"""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!~$|<>:])", r"\\\1", text).replace("\n", "  \n")


def show_article(article, clauses):
    page = clauses[0].page
    with st.container(border=True):
        st.markdown(f"**{article.doc} {article.name}（{article.title}）**")
        for c in clauses:
            st.markdown(plain(c.text))
        parts = "・".join(f"第{c.number}項" for c in clauses if c.number)
        st.caption(f"{parts}　{page}ページ" if parts else f"{page}ページ")
        with st.expander("原文のページを見る"):
            boxes = tuple(b for c in clauses for b in c.boxes)
            st.image(page_image(article.file, page, boxes),
                     caption=f"{article.doc} {page}ページ（色の部分が該当箇所）")


def show_others(hits, title):
    if hits:
        with st.expander(f"{title}（{len(hits)}件）"):
            for h in hits:
                st.markdown(f"**{h.article.doc} {h.article.name}（{h.article.title}）** "
                            f"{h.clause.page}ページ")
                st.markdown(plain(h.clause.text))


def show_reply(turn):
    hits, answer = turn["hits"][:3], turn["answer"]
    if turn["note"]:
        st.caption(turn["note"])
    if answer and answer.found:
        st.markdown(plain(answer.text))
        if answer.unchecked_numbers:
            st.warning("答えの中に、条文にない数字（"
                       + "、".join(answer.unchecked_numbers) + "）があります。原文をご確認ください。")
        st.markdown("**根拠**")
        for e in answer.evidence:
            show_article(e.article, e.clauses)
        used = [e.article for e in answer.evidence]
        show_others([h for h in hits if h.article not in used], "ほかの近い条文")
    elif answer:
        st.markdown("規程の中に、答えになる記載は見つかりませんでした。担当の課にご確認ください。")
        show_others(hits, "近い条文")
    elif not hits:
        st.markdown("関係のある条文が見つかりませんでした。言葉を変えて、もう一度お試しください。")
    else:
        weak = hits[0].score < WEAK
        st.markdown("ぴったり合う条文は見つからなかったかもしれません。近い条文はこちらです。"
                    if weak else "関係のある条文が見つかりました。")
        show_article(hits[0].article, [hits[0].clause])
        show_others(hits[1:], "ほかの候補")


def reply(question, docs, use_ai):
    turn = {"question": question, "answer": None, "note": "", "hits": []}
    query = question
    if use_ai:
        if load_counter().take():
            st.session_state["used"] += 1
        else:
            use_ai, turn["note"] = False, "今日のAIの利用回数が上限に達したため、原文を表示します。"
    try:
        if use_ai:
            talk = [(t["question"], t["answer"].text) for t in history
                    if t["answer"] and t["answer"].found]
            query = answerer.rewrite(question, talk)
            if query != question:
                turn["note"] = f"「{plain(query)}」として調べました。"
        turn["hits"] = engine.search(query, top=CONTEXT, docs=docs)
        if use_ai:
            turn["answer"] = answerer.answer(query, turn["hits"])
    except AnswerError as e:
        print("Gemini APIのエラー:", e, flush=True)
        turn["note"] = "AIの答えを受け取れなかったため、原文を表示します。"
        turn["hits"] = turn["hits"] or engine.search(question, top=CONTEXT, docs=docs)
    return turn


engine, answerer = load_engine(), load_answerer(api_key())
history = st.session_state.setdefault("history", [])
st.session_state.setdefault("used", 0)
names = list(dict.fromkeys(a.doc for a in engine.articles))
left = min(LIMIT_PERSON - st.session_state["used"], load_counter().left()) if answerer else 0

with st.sidebar:
    if answerer:
        st.header("答え方")
        mode = st.radio("答え方", [AI, TEXT], label_visibility="collapsed")
        st.caption(f"AIに質問できる回数：あと{max(left, 0)}回" if left > 0
                   else "AIの利用回数が上限に達しました。原文の表示は続けて使えます。")
    else:
        mode = TEXT
    st.header("探す規程")
    docs = [n for n in names if st.checkbox(n, value=True)]
    if st.button("会話を消す", width="stretch", disabled=not history):
        history.clear()
        st.rerun()
    st.caption("会社と規程はすべて架空です。法令に適合しているかは確認していません。")
    st.caption("個人情報や、実際の社内情報は入力しないでください。"
               + ("質問は、答えを作るためにGoogleのGemini APIへ送られます。" if answerer else ""))

st.header("社内規程チャット")
st.caption("株式会社ツムギノ設備（架空の会社）の規程について、普段の言葉で質問できます。"
           "「～したらどうすればいい？」のように、質問の形で書くと見つかりやすくなります。")

question = st.chat_input("例：出張の日当はいくらですか？", max_chars=200, disabled=not docs)
if not docs:
    st.info("左のメニューで、探す規程を1つ以上選んでください。")

for turn in history:
    with st.chat_message("user"):
        st.markdown(plain(turn["question"]))
    with st.chat_message("assistant"):
        show_reply(turn)

examples = st.empty()
if not history and not question and docs:
    with examples.container():
        st.markdown("**質問の例**")
        for column, text in zip(st.columns(2) * 2, EXAMPLES):
            if column.button(text, width="stretch"):
                question = text

if question and question.strip():
    examples.empty()
    with st.chat_message("user"):
        st.markdown(plain(question))
    with st.chat_message("assistant"):
        with st.spinner("規程を調べています"):
            turn = reply(question.strip(), docs, mode == AI and left > 0)
    history.append(turn)
    st.rerun()
