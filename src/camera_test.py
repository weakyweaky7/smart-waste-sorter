import cv2
import numpy as np
import tensorflow as tf

IMG_SIZE = (224, 224)
THRESHOLD = 0.8

model = tf.keras.models.load_model("models/trash_model.keras")
class_names = ["Metal", "Paper", "Plastic"]  # порядок как в train.py

cap = cv2.VideoCapture(0)

while True:
    ok, frame = cap.read()
    if not ok:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = cv2.resize(rgb, IMG_SIZE)
    probs = model.predict(np.expand_dims(img, 0), verbose=0)[0]
    idx = int(np.argmax(probs))
    conf = float(probs[idx])
    label = class_names[idx] if conf >= THRESHOLD else "unknown"

    cv2.putText(frame, f"{label} {conf:.0%}", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)
    cv2.imshow("Trash sorter", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
