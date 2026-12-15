"""
Журнал экспериментов.
Первый запуск без аргументов: создаёт docs/experiments.csv с версиями v1–v3.
Дальше: python src/log_experiment.py --name v4 --note "что изменил"
"""
import argparse
import csv
import datetime
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "models" / "eval_results.json"
DOCS = ROOT / "docs"
CSV_PATH = DOCS / "experiments.csv"
MD_PATH = DOCS / "experiments.md"

FIELDS = ["дата", "версия", "TrashNet_точность", "свои_точность", "свои_фото",
          "F1_Metal", "F1_Paper", "F1_Plastic", "F1_Background", "примечание"]

SEED = [
    ["2026-12-01", "v1", "92.6%", "84.8%", "33", "0.80", "—", "0.88", "—",
     "первый замер; бумаги и «не мусора» в тесте нет"],
    ["2026-12-01", "v2", "94.2%", "87.5%", "48", "0.80", "—", "0.92", "0.97",
     "добавлен класс «не мусор» (80 фото); бумаги в тесте нет"],
    ["2026-12-01", "v3", "94.1%", "90.5%", "63", "0.82", "0.93", "0.90", "0.97",
     "все четыре класса в тесте (отложена бумага)"],
]


def f1_for(part, names, cls):
    cm = part["matrix"]
    i = names.index(cls)
    if sum(cm[i]) == 0:
        return "—"
    tp = cm[i][i]
    fp = sum(cm[r][i] for r in range(len(cm))) - tp
    fn = sum(cm[i]) - tp
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return f"{f1:.2f}"


def current_row(name, note):
    ev = json.loads(EVAL.read_text(encoding="utf-8"))
    names = ev["labels"]
    test = ev["splits"].get("test")
    val = ev["splits"].get("val")
    return [
        datetime.date.today().isoformat(),
        name,
        f"{val['accuracy']:.1%}" if val else "—",
        f"{test['accuracy']:.1%}" if test else "—",
        str(test["n"]) if test else "0",
        f1_for(test, names, "Metal") if test else "—",
        f1_for(test, names, "Paper") if test else "—",
        f1_for(test, names, "Plastic") if test else "—",
        f1_for(test, names, "Background") if test else "—",
        note,
    ]


def write_markdown(rows):
    lines = [
        "# Журнал экспериментов",
        "",
        "Точность на TrashNet: проверка на публичных фото. "
        "Свои фото: отложенная часть датасета, которой не было в обучении.",
        "",
        "| " + " | ".join(FIELDS) + " |",
        "|" + "---|" * len(FIELDS),
    ]
    for r in rows:
        lines.append("| " + " | ".join(r) + " |")
    MD_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", help="название новой версии, например v4")
    parser.add_argument("--note", default="", help="что изменилось")
    args = parser.parse_args()

    DOCS.mkdir(exist_ok=True)
    if not CSV_PATH.exists():
        with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(FIELDS)
            w.writerows(SEED)

    if args.name:
        row = current_row(args.name, args.note)
        with open(CSV_PATH, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(row)
        print("Добавлено:", row)

    with open(CSV_PATH, encoding="utf-8") as f:
        rows = list(csv.reader(f))[1:]
    write_markdown(rows)
    print(f"Таблица: {MD_PATH}")


if __name__ == "__main__":
    main()
