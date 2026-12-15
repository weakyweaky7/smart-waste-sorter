"""
Дообучение модели на кадрах с ленты (камера Mac, та же вырезка ленты, что на сайте).

Данные:
  data/belt/<Класс>/<предмет>/*.png   — кадры, снятые на сайте в режиме «Сбор датасета»
      Классы: Background (пустая лента), Metal, Paper, Plastic
  data/split/train, data/split/val    — TrashNet и фон (чтобы модель не забыла общие знания)

Что делает:
  1. Каждый 5-й кадр каждого предмета откладывает для проверки (если кадров >= 5).
  2. Кадры с ленты показывает модели много раз с сильной аугментацией
     (сдвиг/масштаб, повороты, отражения, свет, цвет) — так хватает даже 3–10 фото на предмет.
  3. Доучивает текущую модель models/trash_mobilenet.keras, сохраняет models/trash_belt.keras.
  4. Печатает точность на отложенных кадрах ленты и пишет models/belt_eval.json.

Запуск (из папки trash-sorter):  python src/train_belt.py
"""
import json
import math
import random
import shutil
from pathlib import Path

import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parent.parent
BELT = ROOT / "data" / "belt"
SPLIT = ROOT / "data" / "split"
MODELS = ROOT / "models"
BASE_MODEL = MODELS / "trash_mobilenet.keras"
OUT_MODEL = MODELS / "trash_belt.keras"
EVAL_OUT = MODELS / "belt_eval.json"

IMG = 224
BATCH = 32
EPOCHS = 12
# Кадры текущей демо-расстановки (папки с этими словами в названии) модель видит чаще
PRIORITY_WORDS = ("blackbins", "near")
PRIORITY_REPEAT = 3
PUBLIC_PER_CLASS = 250   # сколько фото TrashNet брать на класс (чтобы не забыть общие знания)
HOLDOUT_EVERY = 5        # каждый 5-й кадр предмета — в проверку
SEED = 42
IMG_EXTS = {".jpg", ".jpeg", ".png"}


def images_in(folder: Path):
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)


def seed_background():
    """Фото пустой ленты, сохранённые сайтом раньше, тоже идут в «не мусор»."""
    dst = BELT / "Background" / "saved_references"
    for name in ("empty_belt_reference.png", "empty_belt_reference_oldroi_20261208.png"):
        src = ROOT / "logs" / name
        if src.exists():
            dst.mkdir(parents=True, exist_ok=True)
            if not (dst / name).exists():
                shutil.copy2(src, dst / name)


def collect_belt(labels):
    train, test = [], []
    report = {}
    for ci, cls in enumerate(labels):
        cls_dir = BELT / cls
        if not cls_dir.exists():
            continue
        items = sorted(p for p in cls_dir.iterdir() if p.is_dir()) or [cls_dir]
        for item in items:
            files = images_in(item)
            if not files:
                continue
            for i, f in enumerate(files):
                hold = len(files) >= HOLDOUT_EVERY and i % HOLDOUT_EVERY == HOLDOUT_EVERY - 1
                if hold:
                    test.append((str(f), ci))
                else:
                    k = PRIORITY_REPEAT if any(w in item.name for w in PRIORITY_WORDS) else 1
                    train.extend([(str(f), ci)] * k)
            report[f"{cls}/{item.name}"] = len(files)
    return train, test, report


def collect_public(labels):
    rng = random.Random(SEED)
    train, val = [], []
    for ci, cls in enumerate(labels):
        t = images_in(SPLIT / "train" / cls)
        rng.shuffle(t)
        train += [(str(f), ci) for f in t[:PUBLIC_PER_CLASS]]
        v = images_in(SPLIT / "val" / cls)
        rng.shuffle(v)
        val += [(str(f), ci) for f in v[:60]]
    return train, val


def load_image(path):
    data = tf.io.read_file(path)
    img = tf.io.decode_image(data, channels=3, expand_animations=False)
    return tf.cast(img, tf.float32)


def belt_augment(img, max_scale):
    """Сильная аугментация для кадров с ленты: предмет в разных местах, масштабах и при разном свете.
    max_scale: насколько можно приблизить кадр. Сайт смотрит и на увеличенные в 2 раза куски кадра,
    поэтому пустую ленту приближаем сильно (кусок пустой ленты — тоже «не мусор»), а кадры с
    предметом — умеренно, чтобы предмет не выпал из кадра."""
    img = tf.image.resize(img, (IMG, IMG))
    scale = tf.random.uniform([], 1.0, max_scale)
    size = tf.cast(IMG * scale, tf.int32)
    img = tf.image.resize(img, (size, size))
    img = tf.image.random_crop(img, (IMG, IMG, 3))              # случайный сдвиг
    img = tf.image.random_flip_left_right(img)
    img = tf.image.random_flip_up_down(img)
    img = tf.image.rot90(img, tf.random.uniform([], 0, 4, tf.int32))
    img = tf.image.random_brightness(img, 35.0)
    img = tf.image.random_contrast(img, 0.7, 1.3)
    img = tf.image.random_saturation(img, 0.7, 1.3)
    img = tf.image.random_hue(img, 0.04)
    img = img + tf.random.normal(tf.shape(img), 0.0, 4.0)        # шум камеры
    return tf.clip_by_value(img, 0.0, 255.0)


def make_ds(pairs, augment, repeat=1, shuffle=True, bg_index=-1):
    paths = [p for p, _ in pairs] * repeat
    ys = [y for _, y in pairs] * repeat
    ds = tf.data.Dataset.from_tensor_slices((paths, ys))
    if shuffle:
        ds = ds.shuffle(len(paths), seed=SEED, reshuffle_each_iteration=True)

    def prep(p, y):
        img = load_image(p)
        if augment:
            max_scale = tf.where(tf.equal(y, bg_index), 2.5, 1.5)
            img = belt_augment(img, max_scale)
        else:
            img = tf.image.resize(img, (IMG, IMG))
        return img, y

    return ds.map(prep, num_parallel_calls=4)


def evaluate(model, pairs, labels):
    if not pairs:
        return None
    ds = make_ds(pairs, augment=False, shuffle=False).batch(BATCH)
    probs = model.predict(ds, verbose=0)
    y_true = np.array([y for _, y in pairs])
    y_pred = probs.argmax(axis=1)
    n = len(labels)
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    acc = float((y_true == y_pred).mean())
    wrong = [{"file": Path(pairs[i][0]).relative_to(ROOT).as_posix(),
              "true": labels[y_true[i]], "pred": labels[y_pred[i]],
              "conf": round(float(probs[i].max()), 3)}
             for i in range(len(pairs)) if y_true[i] != y_pred[i]]
    return {"accuracy": acc, "n": len(pairs), "matrix": cm.tolist(), "wrong": wrong}


def print_eval(title, res, labels):
    if res is None:
        print(f"\n{title}: нет кадров для проверки")
        return
    print(f"\n===== {title}: точность {res['accuracy']:.1%} ({res['n']} кадров) =====")
    print(" " * 12 + "".join(f"{c[:8]:>10}" for c in labels))
    for i, c in enumerate(labels):
        print(f"{c:<12}" + "".join(f"{v:>10}" for v in res["matrix"][i]))
    for w in res["wrong"][:10]:
        print(f"  ошибка: {w['file']} — истина {w['true']}, модель {w['pred']} {w['conf']:.0%}")


def main():
    tf.random.set_seed(SEED)
    labels = json.loads((MODELS / "labels.json").read_text(encoding="utf-8"))
    seed_background()

    belt_train, belt_test, report = collect_belt(labels)
    if not belt_train:
        raise SystemExit("В data/belt нет кадров. Сначала снимите их на сайте в режиме «Сбор датасета».")
    print("Кадры с ленты:")
    for k, v in report.items():
        print(f"  {k}: {v}")
    missing = [c for c in labels if not any(y == labels.index(c) for _, y in belt_train)]
    if missing:
        print(f"[!] Нет кадров с ленты для классов: {', '.join(missing)}. "
              "Модель для них будет опираться только на TrashNet.")

    pub_train, pub_val = collect_public(labels)
    repeat = min(60, max(5, math.ceil(len(pub_train) / max(1, len(belt_train)))))
    print(f"\nTrashNet: {len(pub_train)} фото, кадры ленты: {len(belt_train)} × {repeat} повторов "
          f"с аугментацией, на проверку отложено: {len(belt_test)}")

    n_belt, n_pub = len(belt_train) * repeat, len(pub_train)
    bg_index = labels.index("Background") if "Background" in labels else -1
    # Смешиваем два потока по очереди, без огромного буфера готовых картинок в памяти
    # (раньше буфер держал ~1 ГБ, и Mac с 8 ГБ уходил в своп).
    train_ds = tf.data.Dataset.sample_from_datasets(
        [make_ds(belt_train, augment=True, repeat=repeat, bg_index=bg_index),
         make_ds(pub_train, augment=False)],
        weights=[n_belt / (n_belt + n_pub), n_pub / (n_belt + n_pub)],
        seed=SEED, stop_on_empty_dataset=False)
    train_ds = train_ds.batch(BATCH).prefetch(2)
    val_pairs = belt_test or pub_val
    val_ds = make_ds(val_pairs, augment=False, shuffle=False).batch(BATCH)

    model = tf.keras.models.load_model(BASE_MODEL)
    base = next(l for l in model.layers if isinstance(l, tf.keras.Model))
    base.trainable = True
    for layer in base.layers[:-30]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

    print_eval("До дообучения, кадры ленты", evaluate(model, belt_test, labels), labels)

    model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=[
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)])

    model.save(OUT_MODEL)
    res_belt = evaluate(model, belt_test, labels)
    res_pub = evaluate(model, pub_val, labels)
    print_eval("После дообучения, кадры ленты", res_belt, labels)
    print_eval("После дообучения, TrashNet (проверка, что не забыла)", res_pub, labels)

    EVAL_OUT.write_text(json.dumps({"labels": labels, "belt_items": report,
                                    "belt_holdout": res_belt, "public_val": res_pub},
                                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nМодель: {OUT_MODEL}\nОтчёт: {EVAL_OUT}")
    print("Перезапустите сайт — он сам возьмёт новую модель.")


if __name__ == "__main__":
    main()
