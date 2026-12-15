"""
Автосъёмка датасета с ленты: камера Mac сама делает кадр каждые N секунд и пикает.
Сохраняет ту же вырезку ленты (CONVEYOR_ROI из app.py), что видит модель на сайте.

  python src/auto_capture.py --cls Background --item empty --count 30
  python src/auto_capture.py --cls Paper --item paper_demo --count 15
  Классы: Background (пустая лента), Plastic, Paper, Metal

После каждого «дзынь» сдвиньте ленту или переложите / поверните предмет.
Кадры: data/belt/<класс>/<предмет>/
"""
import argparse
import ast
import datetime
import subprocess
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
BELT = ROOT / "data" / "belt"
CLASSES = ("Background", "Plastic", "Paper", "Metal")
TICK = "/System/Library/Sounds/Tink.aiff"
SHOT = "/System/Library/Sounds/Glass.aiff"


def conveyor_roi():
    """Берём рамку ленты прямо из app.py, чтобы съёмка и сайт резали кадр одинаково."""
    for line in (ROOT / "app.py").read_text(encoding="utf-8").splitlines():
        if line.startswith("CONVEYOR_ROI"):
            return ast.literal_eval(line.split("=", 1)[1].split("#")[0].strip())
    return (0.0, 0.0, 1.0, 1.0)


def sound(path):
    subprocess.Popen(["afplay", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cls", required=True, choices=CLASSES)
    ap.add_argument("--item", required=True, help="название предмета латиницей, например paper_demo")
    ap.add_argument("--count", type=int, default=15)
    ap.add_argument("--interval", type=float, default=2.0, help="секунд между кадрами")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--start-delay", type=float, default=5.0)
    args = ap.parse_args()

    out = BELT / args.cls / args.item
    out.mkdir(parents=True, exist_ok=True)
    left, top, right, bottom = conveyor_roi()

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        raise SystemExit("Камера не открылась: разрешите доступ к камере в Настройках macOS → "
                         "Конфиденциальность → Камера.")
    for _ in range(15):  # прогрев: первые кадры тёмные
        cap.read()

    print(f"Снимаю {args.count} кадров: {args.cls}/{args.item}, каждые {args.interval} с. "
          f"Старт через {args.start_delay:.0f} с.", flush=True)
    time.sleep(args.start_delay)

    saved = 0
    while saved < args.count:
        sound(TICK)
        t_end = time.time() + args.interval
        while time.time() < t_end:  # читаем кадры, чтобы в момент съёмки был свежий
            ok, frame = cap.read()
        if not ok:
            continue
        h, w = frame.shape[:2]
        roi = frame[int(h * top):int(h * bottom), int(w * left):int(w * right)]
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        cv2.imwrite(str(out / f"{stamp}.png"), roi)
        saved += 1
        sound(SHOT)
        print(f"  📸 {saved}/{args.count}  ({roi.shape[1]}×{roi.shape[0]})", flush=True)

    cap.release()
    print(f"Готово: {saved} кадров в {out}", flush=True)


if __name__ == "__main__":
    main()
