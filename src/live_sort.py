"""
Живая сортировка: камера ноутбука → модель → Arduino (серво + лента).

Запуск (из папки trash-sorter):
  python src/live_sort.py               # с Arduino
  python src/live_sort.py --no-arduino  # без платы, только распознавание и имитация команд
  python src/live_sort.py --port /dev/cu.usbserial-1410

Клавиши в окне камеры:
  ПРОБЕЛ — отсортировать предмет, который сейчас в рамке
  T      — авто-режим вкл/выкл (сам сортирует, когда предмет держится в рамке ~1.5 с)
  P/A/M  — проверка механики без модели: пластик / бумага / металл + сброс
  D      — только сбросить (лента)
  S      — сброс в исходное положение / проверка связи
  Q      — выход
Каждая сортировка пишется в logs/live_sort.csv.
"""
import argparse
import collections
import csv
import datetime
import threading
import time

import cv2
import numpy as np
import tensorflow as tf

from predict_utils import IMG_SIZE, ROOT, load_model

THRESHOLD = 0.6        # как в app.py, подобран в docs/threshold.md
SMOOTH_FRAMES = 8      # усредняем вероятности по последним кадрам, чтобы ответ не дёргался
AUTO_HOLD_SEC = 1.5    # авто-режим: сколько предмет должен стабильно держаться в рамке
AUTO_COOLDOWN_SEC = 3  # авто-режим: пауза после сортировки
LOG_PATH = ROOT / "logs" / "live_sort.csv"

# Куда что едет (для подписи на экране)
WHERE = {"Plastic": "LEFT", "Paper": "RIGHT", "Metal": "STRAIGHT"}
COLORS = {"Plastic": (255, 160, 0), "Paper": (0, 200, 255), "Metal": (200, 200, 200),
          "Background": (120, 120, 120), "unsure": (0, 0, 255)}


class FakeBridge:
    """Без платы: делает вид, что всё отработало, и печатает команды."""
    port = "имитация"

    def ping(self):
        print("  [имитация] S → READY")
        return True, "READY"

    def sort(self, label):
        from arduino_bridge import CMD
        time.sleep(1.0)
        print(f"  [имитация] {CMD[label]} → READY, D → DONE")
        return True, "DONE"

    def drop(self):
        print("  [имитация] D → DONE")
        return True, "DONE"

    def close(self):
        pass


class Worker:
    """Команды Arduino выполняются в отдельном потоке, чтобы видео не замирало на время сброса."""

    def __init__(self, bridge):
        self.bridge = bridge
        self.busy = False
        self.status = "ready"

    def run(self, title, fn, *args):
        if self.busy:
            return False
        self.busy = True
        self.status = f"{title}..."

        def job():
            try:
                ok, msg = fn(*args)
                self.status = f"{title}: OK" if ok else f"{title}: ERROR {msg}"
                print(("✓ " if ok else "✗ ") + f"{title}: {msg}")
            except Exception as e:  # обрыв USB и т.п.
                ok, msg = False, str(e)
                self.status = f"{title}: LINK LOST"
                print(f"✗ {title}: связь потеряна: {e}")
            finally:
                self.busy = False
            log(title, ok, msg)

        threading.Thread(target=job, daemon=True).start()
        return True


_last_pred = {"label": "", "conf": 0.0}


def log(action, ok, msg):
    new = not LOG_PATH.exists()
    LOG_PATH.parent.mkdir(exist_ok=True)
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["время", "действие", "модель", "уверенность", "успех", "ответ"])
        w.writerow([datetime.datetime.now().strftime("%H:%M:%S"), action,
                    _last_pred["label"], f"{_last_pred['conf']:.2f}", ok, msg])


def drop_only(bridge):
    if isinstance(bridge, FakeBridge):
        return bridge.drop()
    return bridge._ask("D", "DONE", 15)


def center_square(frame):
    h, w = frame.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    return frame[y0:y0 + s, x0:x0 + s], (x0, y0, s)


def put(img, text, y, color=(255, 255, 255), scale=0.8):
    # OpenCV не умеет кириллицу, поэтому надписи на экране по-английски
    cv2.putText(img, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4)
    cv2.putText(img, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-arduino", action="store_true", help="работать без платы")
    ap.add_argument("--port", default=None, help="порт Arduino, по умолчанию ищется сам")
    ap.add_argument("--camera", type=int, default=0, help="номер камеры (0 — камера ноутбука)")
    args = ap.parse_args()

    print("Загружаю модель...")
    model, labels = load_model()

    if args.no_arduino:
        bridge = FakeBridge()
    else:
        from arduino_bridge import ArduinoBridge
        bridge = ArduinoBridge(args.port)
        ok, reply = bridge.ping()
        if not ok:
            raise SystemExit(f"Arduino на {bridge.port} не ответила на S (ответ: {reply or 'тишина'}). "
                             "Прошита ли плата скетчем arduino/trash_sorter?")
    print(f"Arduino: {bridge.port}")
    worker = Worker(bridge)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit("Камера не открылась. Разреши доступ к камере для Terminal / VS Code "
                         "в Настройках macOS → Конфиденциальность → Камера.")

    history = collections.deque(maxlen=SMOOTH_FRAMES)
    auto = False
    stable_label, stable_since = None, 0.0
    cooldown_until = 0.0
    print(__doc__.split("Клавиши в окне камеры:")[1].split("Каждая")[0])

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)  # как зеркало: удобнее держать предмет

        crop, (x0, y0, s) = center_square(frame)
        img = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), IMG_SIZE).astype(np.float32)
        probs = model(img[None], training=False).numpy()[0]
        history.append(probs)
        avg = np.mean(history, axis=0)
        idx = int(avg.argmax())
        label, conf = labels[idx], float(avg[idx])
        _last_pred.update(label=label, conf=conf)

        sortable = conf >= THRESHOLD and label in WHERE
        shown = label if conf >= THRESHOLD else "unsure"
        now = time.time()

        # Авто-режим: тот же предмет стабильно держится в рамке → сортируем
        if sortable and label == stable_label:
            held = now - stable_since
        else:
            stable_label, stable_since, held = (label if sortable else None), now, 0.0
        if auto and sortable and held >= AUTO_HOLD_SEC and now >= cooldown_until and not worker.busy:
            if worker.run(f"sort {label}", bridge.sort, label):
                cooldown_until = now + AUTO_COOLDOWN_SEC
                history.clear()

        # Экран
        color = COLORS.get(shown, (255, 255, 255))
        cv2.rectangle(frame, (x0, y0), (x0 + s, y0 + s), color, 3)
        put(frame, f"{shown} {conf:.0%}" + (f"  -> {WHERE[label]}" if sortable else ""), 40, color, 1.1)
        put(frame, "  ".join(f"{n[:5]} {p:.0%}" for n, p in zip(labels, avg)), 75, scale=0.6)
        put(frame, f"AUTO: {'ON' if auto else 'off'}   Arduino: {worker.status}", 105,
            (0, 255, 0) if auto else (255, 255, 255), 0.6)
        if auto and sortable and not worker.busy:
            put(frame, f"hold... {min(held / AUTO_HOLD_SEC, 1):.0%}", 135, color, 0.6)
        put(frame, "SPACE sort | T auto | P/A/M/D test | S reset | Q quit",
            frame.shape[0] - 15, scale=0.55)
        cv2.imshow("Trash sorter", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord(" "):
            if worker.busy:
                print("Arduino ещё занята")
            elif not sortable:
                print(f"Не отправлено: {'не мусор' if label == 'Background' else 'модель не уверена'} "
                      f"({label} {conf:.0%})")
            else:
                worker.run(f"sort {label}", bridge.sort, label)
                history.clear()
        elif key == ord("t"):
            auto = not auto
            print("Авто-режим:", "ВКЛ" if auto else "выкл")
        elif key in (ord("p"), ord("a"), ord("m")):
            test_label = {"p": "Plastic", "a": "Paper", "m": "Metal"}[chr(key)]
            worker.run(f"test {test_label}", bridge.sort, test_label)
        elif key == ord("d"):
            worker.run("drop", drop_only, bridge)
        elif key == ord("s"):
            worker.run("reset", bridge.ping)

    cap.release()
    cv2.destroyAllWindows()
    while worker.busy:  # даём закончить начатый сброс
        time.sleep(0.1)
    bridge.close()


if __name__ == "__main__":
    main()
