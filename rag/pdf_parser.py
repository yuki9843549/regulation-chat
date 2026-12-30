"""規程のPDFを読み取り、条・項ごとに分ける。"""
import re
from dataclasses import dataclass, field
from pathlib import Path

import pypdfium2 as pdfium

CHAPTER = re.compile(r"^第(\d+)章\s*(.+)$")
ARTICLE = re.compile(r"^第(\d+)条[（(](.+)[）)]$")
CLAUSE = re.compile(r"^(\d+)\.\s*(.+)$")
FOOTER = re.compile(r"^\S+\s+\d+\s*/\s*\d+$")


@dataclass
class Clause:
    """検索の最小単位（項）。項番号のない条では number が 0 になる。"""
    number: int
    page: int
    text: str
    # 色を付ける範囲：(ページ, 左, 下, 右, 上) を行ごとに持つ
    boxes: list[tuple] = field(default_factory=list)


@dataclass
class Article:
    doc: str
    file: str
    chapter: str
    number: int
    title: str
    page: int
    clauses: list[Clause] = field(default_factory=list)

    @property
    def name(self) -> str:
        return f"第{self.number}条"

    @property
    def heading(self) -> str:
        return f"{self.doc} {self.chapter} {self.name}（{self.title}）"

    @property
    def text(self) -> str:
        return "\n".join(
            f"{c.number}. {c.text}" if c.number else c.text for c in self.clauses
        )


def _page_lines(page):
    """行ごとに (文字, 文字を囲む範囲) を返す。右端は、折り返しの判定にも使う。"""
    tp = page.get_textpage()
    text, box = "", None
    for i in range(tp.count_chars()):
        ch = tp.get_text_range(i, 1)
        if ch in ("\r", "\n", "\r\n", ""):
            if text.strip():
                yield text.strip(), box
            text, box = "", None
            continue
        text += ch
        if ch.strip():
            c = tp.get_charbox(i)
            box = c if box is None else (min(box[0], c[0]), min(box[1], c[1]),
                                         max(box[2], c[2]), max(box[3], c[3]))
    if text.strip():
        yield text.strip(), box


def parse_pdf(path) -> list[Article]:
    path = Path(path)
    doc = re.sub(r"^\d+_", "", path.stem)
    articles: list[Article] = []
    chapter, current, wrapped = "", None, False

    pdf = pdfium.PdfDocument(path)
    try:
        pages = [list(_page_lines(p)) for p in pdf]
    finally:
        pdf.close()
    margin = max(box[2] for lines in pages for _, box in lines)

    for page_no, lines in enumerate(pages, 1):
        for line, box in lines:
            if FOOTER.match(line):
                continue
            if m := CHAPTER.match(line):
                chapter, current, wrapped = f"第{m[1]}章 {m[2]}", None, False
                continue
            if line == "附則":
                current, wrapped = None, False
                continue
            if m := ARTICLE.match(line):
                current = Article(doc, path.name, chapter, int(m[1]), m[2], page_no)
                articles.append(current)
                wrapped = False
                continue
            if current is None:
                continue
            m = None if wrapped else CLAUSE.match(line)
            if m:
                current.clauses.append(Clause(int(m[1]), page_no, m[2]))
            elif not current.clauses:
                current.clauses.append(Clause(0, page_no, line))
            else:
                # 右端まで届いた行の続きはつなぎ、それ以外（表の行など）は改行する
                current.clauses[-1].text += ("" if wrapped else "\n") + line
            current.clauses[-1].boxes.append((page_no, *box))
            wrapped = box[2] > margin - 16 and not line.endswith("。")
    return articles


def parse_folder(folder) -> list[Article]:
    articles = []
    for path in sorted(Path(folder).glob("*.pdf")):
        articles += parse_pdf(path)
    if not articles:
        raise FileNotFoundError(f"規程のPDFが見つかりません: {folder}")
    return articles
