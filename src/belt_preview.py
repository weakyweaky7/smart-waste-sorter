"""
Живой предпросмотр камеры с красной рамкой ленты (CONVEYOR_ROI из app.py).
Поставьте ноутбук и ленту так, чтобы лента заполняла рамку. Выход — клавиша Q или Esc.

  python src/belt_preview.py
"""
import cv2

from auto_capture import conveyor_roi


def main():
    left, top, right, bottom = conveyor_roi()
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        raise SystemExit("Камера не открылась.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        p1, p2 = (int(w * left), int(h * top)), (int(w * right) - 1, int(h * bottom) - 1)
        shown = frame.copy()
        shown[:] = (shown * 0.45).astype(shown.dtype)            # затемняем всё вне рамки
        shown[p1[1]:p2[1], p1[0]:p2[0]] = frame[p1[1]:p2[1], p1[0]:p2[0]]
        cv2.rectangle(shown, p1, p2, (0, 0, 255), 4)
        cv2.putText(shown, "Belt must fill the red frame. Q = close", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        cv2.imshow("Belt preview", shown)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
