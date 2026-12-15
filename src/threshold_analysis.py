"""
Анализ порога уверенности.
Для каждого порога: доля ответов, точность на отвеченных фото, число «не уверен».
Результат: docs/threshold.md и docs/threshold.png
"""
import numpy as np
import matplotlib.pyplot as plt

from predict_utils import ROOT, collect, load_model

OUT = ROOT / "docs"
THRESHOLDS = np.round(np.arange(0.30, 0.96, 0.05), 2)
CHOSEN = 0.60


def analyse(probs, y):
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    rows = []
    for t in THRESHOLDS:
        answered = conf >= t
        n = int(answered.sum())
        acc = float((pred[answered] == y[answered]).mean()) if n else float("nan")
        rows.append({"t": t, "n": n, "cov": n / len(y), "acc": acc,
                     "unsure": len(y) - n})
    return rows


def main():
    model, labels = load_model()
    OUT.mkdir(exist_ok=True)

    report = ["# Порог уверенности", "",
              f"Выбранный порог: {CHOSEN:.0%}. «Ответил» — модель выдала результат, "
              "а не «Не уверен».", ""]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    for ax, split in zip(axes, ["test", "val"]):
        probs, y, _ = collect(model, split, labels)
        rows = analyse(probs, y)
        title = "Свои фото (тест)" if split == "test" else "TrashNet (валидация)"

        report += [f"## {title}, {len(y)} фото", "",
                   "| порог | ответила модель | доля ответов | точность на ответах | «не уверен» |",
                   "|---|---|---|---|---|"]
        for r in rows:
            acc = "—" if np.isnan(r["acc"]) else f"{r['acc']:.1%}"
            mark = " **(выбран)**" if abs(r["t"] - CHOSEN) < 1e-6 else ""
            report.append(f"| {r['t']:.0%}{mark} | {r['n']} | {r['cov']:.0%} | "
                          f"{acc} | {r['unsure']} |")
        report.append("")

        ts = [r["t"] for r in rows]
        ax.plot(ts, [r["cov"] for r in rows], "o-", label="доля ответов")
        ax.plot(ts, [0 if np.isnan(r["acc"]) else r["acc"] for r in rows],
                "s-", label="точность на ответах")
        ax.axvline(CHOSEN, color="red", linestyle="--", label="порог 60%")
        ax.set_title(title)
        ax.set_xlabel("порог уверенности")
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.3)
        ax.legend()

    fig.tight_layout()
    fig.savefig(OUT / "threshold.png", dpi=130)
    (OUT / "threshold.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Готово: {OUT / 'threshold.md'} и {OUT / 'threshold.png'}")


if __name__ == "__main__":
    main()
