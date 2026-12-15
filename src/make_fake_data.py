import numpy as np
from pathlib import Path
from PIL import Image

CLASSES = ["Plastic", "Paper", "Metal"]
OBJECTS_PER_CLASS = 6
PHOTOS_PER_OBJECT = 15

rng = np.random.default_rng(0)

for cls in CLASSES:
    for i in range(1, OBJECTS_PER_CLASS + 1):
        obj_dir = Path("data/raw") / cls / f"fake_{i:02d}"
        obj_dir.mkdir(parents=True, exist_ok=True)
        base_color = rng.integers(0, 255, size=3)
        for j in range(PHOTOS_PER_OBJECT):
            noise = rng.integers(-30, 30, size=(224, 224, 3))
            img = np.clip(base_color + noise, 0, 255).astype(np.uint8)
            Image.fromarray(img).save(obj_dir / f"{j:03d}.jpg")

print("Фейковые данные созданы в data/raw/")