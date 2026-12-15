"""
Снимает фото фона с камеры ноутбука: стол, стена, пол, себя, руки, пустая корзина.
Раз в секунду сохраняет кадр в data/public/Background/.
"""
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "public" / "Background"
N_FRAMES = 80
INTERVAL = 1.0
CAMERA_INDEX = 0


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise SystemExit("Камера не открылась. Проверь разрешения для терминала в настройках macOS.")

    # Даём камере прогреться, первые кадры часто тёмные
    for _ in range(10):
        cap.read()
    print("Через 3 секунды начну съёмку. Показывай фон: "
          "стол, стену, пол, себя, руки, пустую корзину.")
    time.sleep(3)

    saved = 0
    while saved < N_FRAMES:
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.2)
            continue
        cv2.imwrite(str(OUT / f"bg_{saved:04d}.jpg"), frame)
        saved += 1
        print(f"  {saved}/{N_FRAMES}")
        time.sleep(INTERVAL)

    cap.release()
    print(f"Готово: {saved} фото в {OUT}")


if __name__ == "__main__":
    main()
