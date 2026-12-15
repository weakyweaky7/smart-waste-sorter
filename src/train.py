"""
MobileNetV2 + transfer learning.
Этап 1: обучаем только новую голову (база заморожена).
Этап 2: дообучаем последние 30 слоёв MobileNetV2 с малым шагом.
Результат: models/trash_mobilenet.keras, models/labels.json
"""
import json
from pathlib import Path

import tensorflow as tf

ROOT = Path(__file__).resolve().parent.parent
SPLIT = ROOT / "data" / "split"
MODELS = ROOT / "models"

IMG_SIZE = (224, 224)
BATCH = 32
SEED = 42
MODEL_PATH = MODELS / "trash_mobilenet.keras"


def load(split: str, shuffle: bool):
    return tf.keras.utils.image_dataset_from_directory(
        SPLIT / split,
        image_size=IMG_SIZE,
        batch_size=BATCH,
        label_mode="int",
        shuffle=shuffle,
        seed=SEED,
    )


def build_model(num_classes: int):
    # Аугментация работает только при обучении
    augment = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.2),
        tf.keras.layers.RandomZoom(0.2),
        tf.keras.layers.RandomTranslation(0.1, 0.1),
        tf.keras.layers.RandomContrast(0.3),
        tf.keras.layers.RandomBrightness(0.25),
    ], name="augment")

    base = tf.keras.applications.MobileNetV2(
        input_shape=IMG_SIZE + (3,), include_top=False, weights="imagenet")
    base.trainable = False

    inputs = tf.keras.Input(shape=IMG_SIZE + (3,))
    x = augment(inputs)                                     # только при обучении
    x = tf.keras.layers.Rescaling(1 / 127.5, offset=-1)(x)  # [0,255] -> [-1,1]
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs), base


def main():
    train_ds = load("train", shuffle=True)
    val_ds = load("val", shuffle=False)
    class_names = train_ds.class_names
    print("Классы:", class_names)

    MODELS.mkdir(exist_ok=True)
    (MODELS / "labels.json").write_text(
        json.dumps(class_names, ensure_ascii=False), encoding="utf-8")

    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.prefetch(tf.data.AUTOTUNE)

    model, base = build_model(len(class_names))
    loss = "sparse_categorical_crossentropy"

    print("\n=== Этап 1: обучаем голову ===")
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss=loss, metrics=["accuracy"])
    model.fit(
        train_ds, validation_data=val_ds, epochs=10,
        callbacks=[
            tf.keras.callbacks.ModelCheckpoint(
                MODEL_PATH, monitor="val_accuracy", save_best_only=True),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=4, restore_best_weights=True),
        ],
    )

    print("\n=== Этап 2: дообучаем последние слои ===")
    base.trainable = True
    for layer in base.layers[:-30]:
        layer.trainable = False
    for layer in base.layers:  # BatchNorm лучше не трогать
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

    model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
                  loss=loss, metrics=["accuracy"])
    model.fit(
        train_ds, validation_data=val_ds, epochs=5,
        callbacks=[
            tf.keras.callbacks.ModelCheckpoint(
                MODEL_PATH, monitor="val_accuracy", save_best_only=True),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=3, restore_best_weights=True),
        ],
    )

    print(f"\nГотово. Модель: {MODEL_PATH}")


if __name__ == "__main__":
    main()