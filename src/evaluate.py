"""
Оценка модели на двух наборах:
  - test (свои фото) — главная оценка
  - val  (TrashNet)  — качество на публичных фото
Печатает precision / recall / F1 и матрицу ошибок.
Сохраняет models/eval_results.json для вкладки «Качество модели» в приложении.
"""
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parent.parent
SPLIT = ROOT / "data" / "split"
MODELS = ROOT / "models"
MODEL_PATH = MODELS / "trash_mobilenet.keras"
EVAL_OUT = MODELS / "eval_results.json"
IMG_SIZE = (224, 224)
BATCH = 32
IMG_EXTS = {".jpg", ".jpeg", ".png"}


def has_images(folder: Path) -> bool:
    return folder.exists() and any(
        p.is_file() and p.suffix.lower() in IMG_EXTS for p in folder.rglob("*"))


def load(split: str, class_names):
    return tf.keras.utils.image_dataset_from_directory(
        SPLIT / split,
        image_size=IMG_SIZE,
        batch_size=BATCH,
        label_mode="int",
        class_names=class_names,  # порядок классов как при обучении
        shuffle=False,
    )


def predict(model, ds):
    y_true, y_pred = [], []
    for images, labels in ds:
        probs = model.predict(images, verbose=0)
        y_pred.extend(np.argmax(probs, axis=1))
        y_true.extend(labels.numpy())
    return np.array(y_true), np.array(y_pred)


def confusion(y_true, y_pred, n):
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def print_report(title, cm, class_names):
    total = cm.sum()
    print(f"\n===== {title} =====")
    print(f"Accuracy: {np.trace(cm) / total:.3f}   (образцов: {total})")
    print(f"{'класс':<12}{'precision':>11}{'recall':>9}{'F1':>9}{'n':>6}")
    for i, c in enumerate(class_names):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        print(f"{c:<12}{prec:>11.3f}{rec:>9.3f}{f1:>9.3f}{cm[i].sum():>6}")

    print("\nМатрица ошибок (строки — истина, столбцы — предсказание):")
    print(" " * 12 + "".join(f"{c[:8]:>10}" for c in class_names))
    for i, c in enumerate(class_names):
        print(f"{c:<12}" + "".join(f"{v:>10}" for v in cm[i]))


def main():
    model = tf.keras.models.load_model(MODEL_PATH)
    class_names = json.loads((MODELS / "labels.json").read_text(encoding="utf-8"))

    results = {"labels": class_names, "splits": {}}

    for split, title in [("val", "Публичные данные (TrashNet, val)"),
                         ("test", "Свои фото (test)")]:
        if not has_images(SPLIT / split):
            if split == "test":
                print("\n[!] Свои фото в data/split/test не найдены. "
                      "Сделайте фото, положите в data/raw и запустите split_dataset.py заново.")
            continue
        y_true, y_pred = predict(model, load(split, class_names))
        cm = confusion(y_true, y_pred, len(class_names))
        print_report(title, cm, class_names)
        results["splits"][split] = {
            "matrix": cm.tolist(),
            "accuracy": float(np.trace(cm) / cm.sum()),
            "n": int(cm.sum()),
        }

    EVAL_OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nРезультаты сохранены: {EVAL_OUT}")


if __name__ == "__main__":
    main()