"""AIの答えを、質問の一覧で確かめる。Gemini APIを使うので、少額の費用がかかる。

python evaluate_answers.py          調整用20問
python evaluate_answers.py --final  本番用50問（仕上げに一度だけ）
"""
import argparse
import csv
import time

from evaluate import EVAL, NO_ANSWER, percent, read_questions
from rag.answer import CONTEXT, Answerer, AnswerError
from rag.search import SearchEngine


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--final", action="store_true", help="本番用50問で測る")
    args = p.parse_args()
    name = "本番用50問" if args.final else "調整用20問"
    output = EVAL / f"AIの答え_{name}.csv"
    if args.final and output.exists():
        raise SystemExit(f"本番用の質問は測定済みです: {output}")
    answerer = Answerer.load()
    if not answerer:
        raise SystemExit("GEMINI_API_KEY が設定されていません（.streamlit/secrets.toml）")

    print(f"モデルを読み込んでいます（回答は {answerer.model}）")
    engine = SearchEngine.load()
    rows, log, times = read_questions(EVAL / f"{name}.csv"), [], []
    count = dict(answered=0, right=0, none=0, rejected=0, error=0, number=0)
    for r in rows:
        start = time.perf_counter()
        hits = engine.search(r["質問"], top=CONTEXT)
        try:
            a = answerer.answer(r["質問"], hits)
        except AnswerError as e:
            count["error"] += 1
            print(f"{r['番号']} エラー {e}")
            log.append([r["番号"], r["種類"], r["質問"], r["正解の要点"], "エラー", "", "", "", ""])
            if count["error"] == len(log) == 3:
                raise SystemExit("3問続けてエラーになったため、中止しました。上の内容を確認してください。")
            continue
        times.append(time.perf_counter() - start)
        cited = [e.article.doc + e.article.name for e in a.evidence]
        expected = r["正解の文書"] + r["正解の条"]
        no_answer = r["種類"] == NO_ANSWER
        if no_answer:
            count["none"] += not a.found
            mark = "OK" if not a.found else "要確認"
        else:
            count["answered"] += a.found
            count["right"] += expected in cited
            mark = "OK" if expected in cited else "要確認"
        count["rejected"] += a.rejected
        count["number"] += bool(a.unchecked_numbers)
        text = a.text if a.found else "記載なし" + ("（根拠を確かめられず取り消し）" if a.rejected else "")
        print(f"\n{r['番号']} [{mark}] {r['質問']}\n  AI：{text}\n  正解：{r['正解の要点']}（{expected or 'なし'}）"
              f"　根拠：{'、'.join(cited) or 'なし'}")
        log.append([r["番号"], r["種類"], r["質問"], r["正解の要点"], text, expected,
                    "、".join(cited), "、".join(a.unchecked_numbers), ""])

    n_no = sum(r["種類"] == NO_ANSWER for r in rows)
    n_yes = len(rows) - n_no
    print(f"\n■ {name}の結果（{answerer.model}）")
    print(f"  答えがある質問で、答えを返した　　　　　{percent(count['answered'], n_yes)}")
    print(f"  答えがある質問で、正しい条を根拠にした　{percent(count['right'], n_yes)}")
    print(f"  答えがない質問で、記載なしと返した　　　{percent(count['none'], n_no)}")
    print(f"  根拠を確かめられず取り消した答え　{count['rejected']}件、"
          f"条文にない数字を含む答え　{count['number']}件、エラー　{count['error']}件")
    if times:
        print(f"  1問あたりの時間（中央値）　{sorted(times)[len(times) // 2]:.1f}秒")
    with open(output, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["番号", "種類", "質問", "正解の要点", "AIの答え", "正解の条",
                    "AIの根拠", "条文にない数字", "人の確認（○か×）"])
        w.writerows(log)
    print(f"\n保存しました: {output}")


if __name__ == "__main__":
    main()
