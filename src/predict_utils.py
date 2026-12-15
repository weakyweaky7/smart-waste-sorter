import json
from pathlib import Path

import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parent.parent
SPLIT = ROOT / "data" / "split"
MODEL_PATH = ROOT / "models" / "trash_mobilenet.keras"
LABELS_PATH = ROOT / "models" / "labels.json"
IMG_SIZE = (224, 224)


def load_model():
    model = tf.keras.models.load_model(MODEL_PATH)
    labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    return model, labels


def collect(model, split, labels):
    """Возвращает вероятности, истинные классы и пути к файлам в одном порядке."""
    ds = tf.keras.utils.image_dataset_from_directory(
        SPLIT / split,
        image_size=IMG_SIZE,
        batch_size=32,
        label_mode="int",
        class_names=labels,
        shuffle=False,
    )
    probs, y = [], []
    for images, lab in ds:
        probs.append(model.predict(images, verbose=0))
        y.extend(lab.numpy().tolist())
    return np.concatenate(probs), np.array(y), list(ds.file_paths)
