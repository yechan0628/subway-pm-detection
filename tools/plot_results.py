"""results/eval/*.json 으로 README 그래프(docs/img/results_59.png)를 그린다.

정확도 = (알림이 울린 PM 영상 + 알림이 없던 PM 없는 영상) / 전체 영상
사용: python tools/plot_results.py
"""
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "results" / "eval"
PM = {"kickboard", "balance", "skateboard", "bicycle"}

for name in ("Noto Sans CJK KR", "NanumGothic", "NanumSquare", "Malgun Gothic"):
    if any(name in f.name for f in font_manager.fontManager.ttflist):
        matplotlib.rcParams["font.family"] = name
        break
matplotlib.rcParams["axes.unicode_minus"] = False


def summary(path):
    d = json.load(open(path))
    rows = d["rows"]
    pm = [r for r in rows if r["class"] in PM]
    safe = [r for r in rows if r["class"] not in PM]
    caught = sum(1 for r in pm if r["alerts"])
    quiet = sum(1 for r in safe if not r["alerts"])
    fa = sum(len(r["alerts"]) for r in safe)
    return {"acc": 100 * (caught + quiet) / len(rows), "caught": caught, "npm": len(pm), "fa": fa}


def bars(ax, labels, items, title, hi):
    accs = [s["acc"] for s in items]
    colors = ["#0B4580" if i == hi else "#9DB5C9" for i in range(len(items))]
    b = ax.bar(labels, accs, color=colors, width=0.6)
    for rect, s in zip(b, items):
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 1.2,
                f"{s['acc']:.1f}%", ha="center", fontsize=12, fontweight="bold")
        ax.text(rect.get_x() + rect.get_width() / 2, 4,
                f"PM {s['caught']}/{s['npm']}\n오알림 {s['fa']}회", ha="center", fontsize=9.5, color="white")
    ax.set_ylim(0, 110)
    ax.set_title(title, fontsize=12.5, loc="left")
    ax.set_ylabel("영상 판정 정확도 (%)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#E5E7EB")
    ax.set_axisbelow(True)


models = [("7차\n60 epoch", "eval59_pm9_v7.json"), ("7차\n120 epoch", "eval59_pm9_v7_e120.json"),
          ("8차\n+525장", "eval59_pm9_v8_ft25.json")]
votes = [("투표 없음\n확신도 0.25", "ablation_v8_novote_c025.json"),
         ("7중 5 투표\n확신도 0.25", "ablation_v8_n7m5_c025.json"),
         ("12중 8 투표\n확신도 0.55", "eval59_pm9_v8_ft25.json")]

fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6))
bars(a1, [l for l, _ in models], [summary(EV / f) for _, f in models],
     "① 모델 비교 (59개 영상, 12중 8 투표)", hi=1)
bars(a2, [l for l, _ in votes], [summary(EV / f) for _, f in votes],
     "② 판정 방식 비교 (8차 모델)", hi=2)
fig.suptitle("실제 영상 59개 (PM 31 · PM 없음 28) 시스템 평가", fontsize=14, fontweight="bold")
fig.tight_layout()
out = ROOT / "docs" / "img" / "results_59.png"
fig.savefig(out, dpi=130)
print("저장:", out)
