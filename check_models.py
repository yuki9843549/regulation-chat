"""モデルが正しく動いているかを、公式ページに載っている値と比べて確かめる。"""
import time

from rag.models import Embedder, Reranker

print("モデルを読み込みます（初回だけ、約300MBをダウンロードします）")
start = time.perf_counter()
embedder, reranker = Embedder.load(), Reranker.load()
print(f"読み込み: {time.perf_counter() - start:.1f}秒")

# ruri-v3-30m の公式ページの例文と、そこに書かれている近さの値
v = embedder.encode([
    "川べりでサーフボードを持った人たちがいます",
    "サーファーたちが川べりに立っています",
    "トピック: 瑠璃色のサーファー",
    "検索クエリ: 瑠璃色はどんな色？",
])
ok = True
for a, b, expected in ((0, 1, 0.9540), (0, 2, 0.8512), (0, 3, 0.7322), (2, 3, 0.8910)):
    actual = float(v[a] @ v[b])
    good = abs(actual - expected) < 0.01
    ok &= good
    print(f"意味の近さ: {actual:.4f}（公式 {expected:.4f}） {'OK' if good else 'NG'}")

s = reranker.scores("有給休暇の申請期限は？", [
    "年次有給休暇を取得するときは、取得する日の3営業日前までに申請する。",
    "現場では、保護帽と安全靴を必ず着用する。"])
good = s[0] > s[1]
ok &= bool(good)
print(f"並べ替え: 関係のある文 {s[0]:.3f} / 関係のない文 {s[1]:.3f} {'OK' if good else 'NG'}")
print("結果: 問題ありません" if ok else "結果: 値が合いません。この画面の内容を知らせてください")
raise SystemExit(0 if ok else 1)
