"""
Фото фона из COCO без полного архива с фото (780 МБ).
1. Аннотации (~240 МБ) нужны только чтобы отфильтровать фото с посудой и т.п.
   Докачка с места остановки через HTTP Range.
2. 400 выбранных фото скачиваются отдельными файлами (~65 МБ, в несколько потоков).
Результат: data/public/Background/. Лицензия COCO: CC BY 4.0.
"""
import json
import random
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "public" / "Background"
CACHE = ROOT / "coco_cache"
N_TARGET = 400
SEED = 42
THREADS = 8

ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
IMG_URL = "http://images.cocodataset.org/val2017/{}"

# Категории COCO, которые могут быть похожи на мусор — фото с ними не берём
BAD_CATS = {
    "bottle", "wine glass", "cup", "bowl", "fork", "knife", "spoon",
    "banana", "apple", "orange", "vase", "book", "scissors",
}


def archive_is_valid(path: Path) -> bool:
    try:
        with zipfile.ZipFile(path) as z:
            return z.testzip() is None
    except zipfile.BadZipFile:
        return False


def ensure_annotations() -> Path:
    dest = CACHE / "annotations.zip"
    CACHE.mkdir(exist_ok=True)

    if dest.exists() and archive_is_valid(dest):
        print("Аннотации уже скачаны")
        return dest

    start = dest.stat().st_size if dest.exists() else 0
    print(f"Скачиваю аннотации, продолжаю с {start / 1024**2:.1f} МБ...")

    req = urllib.request.Request(ANN_URL, headers={"Range": f"bytes={start}-"})
    try:
        resp = urllib.request.urlopen(req, timeout=60)
    except urllib.error.HTTPError as e:
        if e.code == 416:  # файл уже скачан целиком, но не проверен
            if archive_is_valid(dest):
                print("Аннотации уже скачаны")
                return dest
            dest.unlink()
            start = 0
            resp = urllib.request.urlopen(ANN_URL, timeout=60)
        else:
            raise

    # 206 — сервер продолжил с нужного места, 200 — отдал файл целиком с начала
    mode = "ab" if (start and resp.status == 206) else "wb"
    with resp, open(dest, mode) as f:
        while chunk := resp.read(1 << 20):
            f.write(chunk)

    if not archive_is_valid(dest):
        raise SystemExit("Архив аннотаций повреждён. Удали coco_cache/annotations.zip и запусти снова.")
    print("Аннотации скачаны")
    return dest


def fetch_one(fn: str) -> bool:
    dest = OUT / fn
    if dest.exists():
        return True
    tmp = dest.with_suffix(".part")
    for _ in range(3):
        try:
            with urllib.request.urlopen(IMG_URL.format(fn), timeout=30) as r:
                tmp.write_bytes(r.read())
            tmp.rename(dest)
            return True
        except Exception:
            continue
    return False


def main():
    ann_zip = ensure_annotations()

    with zipfile.ZipFile(ann_zip) as z:
        data = json.loads(z.read("annotations/instances_val2017.json"))

    cat_names = {c["id"]: c["name"] for c in data["categories"]}
    bad_ids = {cid for cid, name in cat_names.items() if name in BAD_CATS}
    bad_images = {a["image_id"] for a in data["annotations"]
                  if a["category_id"] in bad_ids}

    files = [im["file_name"] for im in data["images"]
             if im["id"] not in bad_images]
    print(f"Подходящих фото: {len(files)}")

    random.Random(SEED).shuffle(files)
    files = files[:N_TARGET]

    OUT.mkdir(parents=True, exist_ok=True)
    print(f"Скачиваю {len(files)} фото ({THREADS} потоков)...")

    ok_count = 0
    with ThreadPoolExecutor(THREADS) as ex:
        for i, ok in enumerate(ex.map(fetch_one, files), start=1):
            ok_count += ok
            if i % 50 == 0:
                print(f"  {i}/{len(files)}")

    print(f"Готово: {ok_count} фото в {OUT}")
    if ok_count < len(files):
        print(f"Не скачалось {len(files) - ok_count}. Запусти скрипт ещё раз, "
              "уже скачанные файлы он пропустит.")


if __name__ == "__main__":
    main()