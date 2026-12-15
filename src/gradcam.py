"""
Карта внимания модели (CAM): где модель «смотрит» на фото.
Строит тепловые карты для ошибок и правильных ответов на тестовой выборке.
Результат: docs/gradcam.png
"""
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from PIL import Image

from predict_utils import IMG_SIZE, ROOT, collect, load_model

OUT = ROOT / "docs"


def find_base(model):
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model) and "mobilenet" in layer.name.lower():
            return layer
    raise RuntimeError("MobileNetV2 внутри модели не найден")


def build_cam(model):
    base = find_base(model)
    conv = tf.keras.Model(base.input, base.get_layer("out_relu").output)
    W = model.layers[-1].get_weights()[0]
    return conv, W


def cam_for(conv, W, img, class_idx):
    x = img[None] / 127.5 - 1.0
    A = conv.predict(x, verbose=0)[0]
    cam = np.maximum(A @ W[:, class_idx], 0)
    cam = cam / (cam.max() + 1e-8)
    return tf.image.resize(cam[..., None], IMG_SIZE).numpy()[..., 0]


def load_rgb(path):
    img = Image.open(path).convert("RGB").resize(IMG_SIZE, Image.BILINEAR)
    return np.array(img, dtype=np.float32)


def main():
    model, labels = load_model()
    conv, W = build_cam(model)
    probs, y, paths = collect(model, "test", labels)
    pred = probs.argmax(axis=1)
    conf = probs.max(axis=1)

    wrong = np.where(pred != y)[0][:8]
    right = np.where(pred == y)[0][:4]
    picks = list(wrong) + list(right)

    cols = 4
    rows = int(np.ceil(len(picks) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 3.6 * rows))
    axes = np.array(axes).reshape(-1)
    for ax in axes:
        ax.axis("off")

    for ax, i in zip(axes, picks):
        img = load_rgb(paths[i])
        cam = cam_for(conv, W, img, pred[i])
        ax.imshow(img.astype(np.uint8))
        ax.imshow(cam, cmap="jet", alpha=0.45)
        status = "верно" if pred[i] == y[i] else "ОШИБКА"
        ax.set_title(f"истина: {labels[y[i]]}\n"
                     f"модель: {labels[pred[i]]} {conf[i]:.0%} ({status})", fontsize=9)

    fig.suptitle("Где модель смотрит: красное и жёлтое — важно для решения", fontsize=12)
    fig.tight_layout()
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "gradcam.png", dpi=130)
    print(f"Сохранено: {OUT / 'gradcam.png'} (ошибок показано: {len(wrong)})")


if __name__ == "__main__":
    main()
