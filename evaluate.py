"""検索の方式を、同じ質問で比べる。

python evaluate.py          調整用20問で比べる（何度でも可）
python evaluate.py --final  本番用50問で測る（仕上げに一度だけ）
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np

from rag.search import METHODS, RERANK, WORD, SearchEngine, DOCS
from rag.pdf_parser import parse_folder

EVAL = Path(__file__).resolve().parent / "eval"
NO_ANSWER = "文書に答えがない質問"


def read_questions(path):
    data = path.read_bytes()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("cp932")      # Excelで保存し直した場合
    return list(csv.DictReader(text.splitlines()))


def rank_of(hits, row):
    for i, h in enumerate(hits, 1):
        if (h.article.doc, h.article.name) == (row["正解の文書"], row["正解の条"]):
            return i
    return None


def percent(ok, total):
    return f"{ok}/{total}（{ok / total:.0%}）"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--final", action="store_true", help="本番用50問で測る")
    p.add_argument("--words-only", action="store_true", help="モデルなしで単語の検索だけを測る")
    args = p.parse_args()

    name = "本番用50問" if args.final else "調整用20問"
    output = EVAL / f"結果_{name}.csv"
    if args.final and output.exists():
        raise SystemExit(f"本番用の質問は測定済みです: {output}")
    rows = read_questions(EVAL / f"{name}.csv")
    if args.words_only:
        engine, methods = SearchEngine(parse_folder(DOCS)), [WORD]
    else:
        print("モデルを読み込んでいます")
        engine, methods = SearchEngine.load(), METHODS

    answered = [r for r in rows if r["種類"] != NO_ANSWER]
    kinds = list(dict.fromkeys(r["種類"] for r in answered))
    log, best = [], {}
    print(f"\n{name}：答えがある{len(answered)}問で、正しい条が入った数")
    for method in methods:
        times = []
        for r in rows:
            start = time.perf_counter()
            hits = engine.search(r["質問"], method, top=3)
            times.append(time.perf_counter() - start)
            rank = rank_of(hits, r)
            log.append([method, r["番号"], r["種類"], r["質問"], r["正解の文書"],
                        r["正解の条"], rank or ""]
                       + [f"{h.article.doc}{h.article.name}（{h.score:.3f}）" for h in hits])
            best[method, r["番号"]] = rank, hits[0].score if hits else 0.0
        ranks = [best[method, r["番号"]][0] for r in answered]
        print(f"\n■ {method}　1問あたり{np.median(times) * 1000:.0f}ミリ秒")
        print(f"  1位が正解　　{percent(sum(x == 1 for x in ranks), len(ranks))}")
        print(f"  3位以内に正解{percent(sum(x is not None for x in ranks), len(ranks))}")
        for k in kinds:
            sub = [best[method, r["番号"]][0] for r in answered if r["種類"] == k]
            print(f"    {k}：1位 {sum(x == 1 for x in sub)}/{len(sub)}、"
                  f"3位以内 {sum(x is not None for x in sub)}/{len(sub)}")

    if RERANK in methods:
        yes = sorted(best[RERANK, r["番号"]][1] for r in answered)
        no = sorted((best[RERANK, r["番号"]][1] for r in rows if r["種類"] == NO_ANSWER),
                    reverse=True)
        print("\n■ 「記載なし」の判定に使う点数（並べ替えの1位の点数）")
        print("  答えがある質問（低い順）：" + " ".join(f"{x:.3f}" for x in yes[:8]))
        print("  答えがない質問（高い順）：" + " ".join(f"{x:.3f}" for x in no[:8]))

    if not args.words_only:
        with open(output, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["方式", "番号", "種類", "質問", "正解の文書", "正解の条",
                        "正解の順位", "1位", "2位", "3位"])
            w.writerows(log)
        print(f"\n1問ごとの結果を保存しました: {output}")


if __name__ == "__main__":
    main()
