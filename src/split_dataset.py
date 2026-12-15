"""
Готовит выборки:
  data/public/<Class>/          -> делим на train / val (80/20)
  data/raw/<Class>/<предмет>/   -> всё идёт в test (в обучении не участвуют)
Результат: data/split/{train,val,test}/<Class>/
"""
import random
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PUBLIC = ROOT / "data" / "public"
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "split"

CLASSES = ["Metal", "Paper", "Plastic", "Background"]
IMG_EXTS = {".jpg", ".jpeg", ".png"}
VAL_RATIO = 0.2
SEED = 42


def images_in(folder: Path):
    if not folder.exists():
        return []
    return sorted(p for p in folder.rglob("*")
                  if p.is_file() and p.suffix.lower() in IMG_EXTS)


def copy_files(files, dest_dir: Path, prefix: str):
    dest_dir.mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(files):
        shutil.copy2(f, dest_dir / f"{prefix}_{i:04d}{f.suffix.lower()}")


def main():
    random.seed(SEED)

    if OUT.exists():
        shutil.rmtree(OUT)
    for split in ("train", "val", "test"):
        for cls in CLASSES:
            (OUT / split / cls).mkdir(parents=True, exist_ok=True)

    # 1. Публичные данные: делим на train и val
    for cls in CLASSES:
        files = images_in(PUBLIC / cls)
        if not files:
            raise SystemExit(
                f"Нет фото в {PUBLIC / cls}. "
                "Для Background сначала запусти src/fetch_background.py, "
                "для остальных классов нужен TrashNet.")
        random.shuffle(files)
        n_val = int(len(files) * VAL_RATIO)
        copy_files(files[n_val:], OUT / "train" / cls, "public")
        copy_files(files[:n_val], OUT / "val" / cls, "public")

    # 2. Свои фото: всё в test, по одной подпапке на предмет
    for cls in CLASSES:
        cls_dir = RAW / cls
        if not cls_dir.exists():
            print(f"[!] Нет папки {cls_dir}")
            continue
        for obj_dir in sorted(p for p in cls_dir.iterdir() if p.is_dir()):
            copy_files(images_in(obj_dir), OUT / "test" / cls, obj_dir.name)

    # Отчёт
    print(f"{'split':<8}" + "".join(f"{c:>12}" for c in CLASSES))
    for split in ("train", "val", "test"):
        counts = [len(images_in(OUT / split / c)) for c in CLASSES]
        print(f"{split:<8}" + "".join(f"{n:>12}" for n in counts))
    if all(len(images_in(OUT / "test" / c)) == 0 for c in CLASSES):
        print("\n[!] test пустой: своих фото пока нет. Обучение пройдёт, "
              "но оценка на своих фото будет невозможна.")


if __name__ == "__main__":
    main()