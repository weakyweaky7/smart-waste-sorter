import csv
import datetime
import hashlib
import io
import json
import os
import re
import sys
import time
from collections import deque

# arduino_bridge.py лежит в src/
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from results_tab import render_results_tab

MODEL_PATH = "models/trash_mobilenet.keras"
# Модель, доученная на кадрах с ленты (src/train_belt.py). Если она есть, сайт берёт её
# и классифицирует кадр ленты как есть: пустую ленту модель сама узнаёт как «Не мусор».
BELT_MODEL_PATH = "models/trash_belt.keras"
BELT_DATA_DIR = "data/belt"
DATASET_CLASSES = {"Background": "Пустая лента", "Plastic": "Пластик",
                   "Paper": "Бумага", "Metal": "Металл"}
LABELS_PATH = "models/labels.json"
EVAL_PATH = "models/eval_results.json"
HISTORY_PATH = "logs/history.csv"
LIVE_STATUS_PATH = "logs/live_status.json"
EMPTY_BELT_PATH = "logs/empty_belt_reference.png"
EMPTY_BELT_META_PATH = "logs/empty_belt_reference.json"
PHOTOS_DIR = "logs/photos"
HISTORY_FIELDS = ["время", "файл", "результат", "уверенность_%", "путь"]
HISTORY_MAX = 50
IMG_SIZE = 224
THRESHOLD = 0.6
# Доля широкого кадра ноутбука, в которой на присланном фото находится лента.
# По фото установки рамка обрезана по конвейеру, оставляя минимум окружения.
CONVEYOR_ROI = (0.46, 0.39, 0.81, 1.0)  # left, top, right, bottom



def crop_conveyor(frame):
    """Crop laptop-camera frames to the conveyor area seen in the setup photo."""
    width, height = frame.size
    left, top, right, bottom = CONVEYOR_ROI
    return frame.crop((int(width * left), int(height * top),
                       int(width * right), int(height * bottom)))


def save_empty_belt_reference(conveyor_image):
    os.makedirs(os.path.dirname(EMPTY_BELT_PATH), exist_ok=True)
    conveyor_image.save(EMPTY_BELT_PATH, format="PNG")
    with open(EMPTY_BELT_META_PATH, "w", encoding="utf-8") as f:
        json.dump({"roi": list(CONVEYOR_ROI), "size": list(conveyor_image.size)}, f)


def isolate_object_from_belt(conveyor_image):
    """Return a white-background object crop; return None when the belt looks empty."""
    if not os.path.exists(EMPTY_BELT_PATH):
        return None, "Сначала сохраните фото пустого конвейера как фон."

    try:
        with open(EMPTY_BELT_META_PATH, encoding="utf-8") as f:
            metadata = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None, "Фон конвейера устарел. Снимите пустую ленту и сохраните фон заново."
    if metadata.get("roi") != list(CONVEYOR_ROI) or metadata.get("size") != list(conveyor_image.size):
        return None, "Кадр камеры изменился. Снимите пустой конвейер и сохраните фон заново."

    size = (IMG_SIZE, IMG_SIZE)
    current = conveyor_image.convert("RGB").resize(size, Image.Resampling.BILINEAR)
    with Image.open(EMPTY_BELT_PATH) as reference_file:
        reference = reference_file.convert("RGB").resize(size, Image.Resampling.BILINEAR)

    current_array = np.asarray(current, dtype=np.int16)
    reference_array = np.asarray(reference, dtype=np.int16)
    # Убираем общий сдвиг яркости/цвета от автоэкспозиции, чтобы он не выглядел предметом.
    exposure_shift = np.median(current_array - reference_array, axis=(0, 1))
    aligned_current = np.clip(current_array - exposure_shift, 0, 255).astype(np.int16)
    difference = np.max(np.abs(aligned_current - reference_array), axis=2)
    changed_fraction = float(np.mean(difference > 32))
    mean_difference = float(np.mean(difference))

    # Пустая лента совпадает с сохранённым фоном. Не отдаём её классификатору.
    if changed_fraction < 0.025 and mean_difference < 7.0:
        return None, "На конвейере не вижу предмет. Лента не отправлена в сортировку."

    mask = Image.fromarray((difference > 28).astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(7))
    mask_array = np.asarray(mask, dtype=np.uint8) > 0
    isolated = np.where(mask_array[..., None], current_array, 245).clip(0, 255).astype(np.uint8)
    return Image.fromarray(isolated, mode="RGB"), None

CLASS_INFO = {
    "Metal": {
        "title": "Металл", "color": "#64748b", "icon": "🥫", "hint": "Банки, крышки, фольга",
        "tip": "Сдай в контейнер для металла. Банки лучше сплющить.",
    },
    "Paper": {
        "title": "Бумага", "color": "#2563eb", "icon": "📄", "hint": "Листы, картон, упаковка",
        "tip": "Сдай в контейнер для макулатуры. Убери скотч и сложи лист.",
    },
    "Plastic": {
        "title": "Пластик", "color": "#d97706", "icon": "🧴", "hint": "Бутылки, пакеты, контейнеры",
        "tip": "Сдай в контейнер для пластика. Сплющи бутылку, если можно.",
    },
    "Background": {
        "title": "Не мусор", "color": "#94a3b8", "icon": "🔍", "hint": "Фото без отхода",
        "tip": "На фото нет отхода. Сними предмет крупнее и на светлом фоне.",
    },
}

st.set_page_config(page_title="Сортировка отходов", page_icon="♻️", layout="wide")

CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {font-family: 'Inter', -apple-system, sans-serif;}
    #MainMenu, footer, header {visibility: hidden;}
    .block-container {max-width: 1040px; padding-top: 1.5rem; padding-bottom: 2rem;}
    .stApp {background: linear-gradient(180deg, #f5f7f4 0%, #eef2ee 100%);}

    /* Hero */
    .hero {
        background: linear-gradient(135deg, #1f7a4d 0%, #2f9e66 55%, #5cc283 100%);
        border-radius: 18px; padding: 2rem 2.2rem; color: #fff;
        box-shadow: 0 10px 30px rgba(31,122,77,0.18); margin-bottom: 1.5rem;
    }
    .hero h1 {font-size: 2rem; font-weight: 700; margin: 0 0 0.35rem 0; letter-spacing: -0.02em;}
    .hero p {margin: 0; opacity: 0.92; font-size: 1rem; line-height: 1.5;}
    .chips {display: flex; gap: 0.5rem; flex-wrap: wrap; margin-top: 1rem;}
    .chip {
        background: rgba(255,255,255,0.18); border: 1px solid rgba(255,255,255,0.3);
        border-radius: 999px; padding: 0.25rem 0.75rem; font-size: 0.82rem;
    }

    /* Cards */
    .card {
        background: #ffffff; border: 1px solid #e6ebe6; border-radius: 16px;
        padding: 1.3rem 1.5rem; box-shadow: 0 2px 10px rgba(15,23,42,0.04);
        margin-bottom: 1rem;
    }
    .label {
        color: #64748b; font-size: 0.72rem; font-weight: 600;
        text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 0.5rem;
    }
    .result-head {display: flex; align-items: center; gap: 0.7rem; margin-bottom: 0.2rem;}
    .result-icon {font-size: 2rem; line-height: 1;}
    .result-name {font-size: 1.75rem; font-weight: 700; color: #0f172a; letter-spacing: -0.01em;}
    .conf-badge {
        display: inline-block; margin-top: 0.3rem; padding: 0.2rem 0.6rem;
        border-radius: 999px; font-size: 0.85rem; font-weight: 600;
    }
    .muted {color: #475569; font-size: 0.95rem; line-height: 1.5;}
    .tip {
        color: #0f172a; margin-top: 0.9rem; padding: 0.8rem 1rem; line-height: 1.55;
        background: #f1f8f4; border-radius: 12px; font-size: 0.95rem;
    }

    /* Probabilities */
    .prob-row {display: flex; align-items: center; gap: 0.9rem; margin: 0.7rem 0;}
    .prob-name {width: 96px; font-size: 0.92rem; color: #0f172a; font-weight: 500;}
    .prob-track {flex: 1; height: 8px; background: #edf1ed; border-radius: 999px; overflow: hidden;}
    .prob-fill {height: 100%; border-radius: 999px; transition: width 0.4s ease;}
    .prob-val {
        width: 60px; text-align: right; font-size: 0.88rem; color: #334155;
        font-variant-numeric: tabular-nums; font-weight: 500;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {background: #ffffff; border-right: 1px solid #e6ebe6;}
    .side-h {
        color: #1f7a4d; font-size: 0.72rem; font-weight: 700; text-transform: uppercase;
        letter-spacing: 0.08em; margin: 1.4rem 0 0.6rem 0;
    }
    .side-text {color: #334155; font-size: 0.9rem; line-height: 1.6;}
    .side-item {
        display: flex; align-items: center; gap: 0.6rem; margin-bottom: 0.7rem;
        font-size: 0.92rem; color: #0f172a; font-weight: 500;
    }
    .side-item span.dot {width: 10px; height: 10px; border-radius: 50%; flex-shrink: 0;}
    .side-item small {color: #64748b; font-weight: 400; display: block; font-size: 0.82rem;}

    /* Upload / camera */
    .stTabs [data-baseweb="tab-list"] {gap: 1.2rem;}
    .stTabs [data-baseweb="tab"] {font-weight: 500;}
    [data-testid="stFileUploaderDropzone"] {border-radius: 14px; background: #ffffff;}
    [data-testid="stImage"] img {border-radius: 14px;}

    /* Confusion matrix */
    .cm-table {border-collapse: collapse; width: 100%; font-size: 0.9rem; margin: 0.6rem 0 1rem 0;}
    .cm-table th, .cm-table td {
        padding: 0.55rem 0.4rem; text-align: center; border: 1px solid #e6ebe6;
        font-variant-numeric: tabular-nums;
    }
    .cm-table thead th {background: #f8faf8; color: #475569; font-weight: 600; font-size: 0.82rem;}
    .cm-table th.row {text-align: left; background: #f8faf8; color: #0f172a; font-weight: 600;}

    /* Footer */
    .footer {
        background: #ffffff; border: 1px solid #e6ebe6; border-radius: 16px;
        padding: 1.3rem 1.5rem; margin-top: 2rem;
        display: flex; justify-content: space-between; flex-wrap: wrap; gap: 1.5rem;
    }
    .foot-col {min-width: 240px;}
    .foot-col.right {text-align: right;}
    .foot-label {
        color: #64748b; font-size: 0.72rem; font-weight: 600; text-transform: uppercase;
        letter-spacing: 0.08em; margin-bottom: 0.4rem;
    }
    .foot-line {color: #0f172a; font-size: 0.93rem; line-height: 1.75;}
</style>
"""


def title_of(name):
    return CLASS_INFO.get(name, {}).get("title", name)


def load_labels(path):
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, list):
        return raw
    if all(isinstance(v, int) for v in raw.values()):
        raw = {v: k for k, v in raw.items()}
    return [raw[k] for k in sorted(raw, key=lambda k: int(k))]


@st.cache_resource(show_spinner="Загружаю модель...")
def load_model():
    path = BELT_MODEL_PATH if os.path.exists(BELT_MODEL_PATH) else MODEL_PATH
    model = tf.keras.models.load_model(path)
    labels = load_labels(LABELS_PATH)
    return model, labels


BELT_MODEL = os.path.exists(BELT_MODEL_PATH)


# ---------- Распознавание маленьких предметов на ленте ----------
# Решение принимается по целому кадру. Кроме него модель смотрит на 9 увеличенных кусков
# (сетка 3×3, каждый кусок — половина кадра), чтобы показать, где именно лежит предмет.
CROP_FRACTION = 0.5
CROP_GRID = 3


def belt_crops(img):
    w, h = img.size
    cw, ch = int(w * CROP_FRACTION), int(h * CROP_FRACTION)
    boxes = [(0, 0, w, h)]
    for gy in range(CROP_GRID):
        for gx in range(CROP_GRID):
            x0 = round((w - cw) * gx / (CROP_GRID - 1))
            y0 = round((h - ch) * gy / (CROP_GRID - 1))
            boxes.append((x0, y0, x0 + cw, y0 + ch))
    return boxes


def classify_belt(model, labels, img):
    """Возвращает (класс, уверенность, вероятности, рамка, где найден предмет).
    Решение — по целому кадру: модель доучена на ленте, и так точнее всего
    (128/128 кадров, ни одной пустой ленты, принятой за мусор). Увеличенные куски кадра
    нужны только чтобы показать красной рамкой, где лежит предмет."""
    boxes = belt_crops(img)
    batch = np.stack([np.asarray(img.crop(b).resize((IMG_SIZE, IMG_SIZE)), dtype=np.float32)
                      for b in boxes])
    probs = model.predict(batch, verbose=0)
    idx = int(probs[0].argmax())
    box = boxes[0]
    if labels[idx] != "Background":
        box = boxes[1 + int(probs[1:, idx].argmax())]  # кусок, где этот класс виден сильнее всего
    return labels[idx], float(probs[0, idx]), probs[0], box


# ---------- Снимок камерой Mac напрямую ----------
# Браузерная камера отдаёт кадр разной формы (иногда вертикальный), и рамка ленты ложится
# не туда. Камера Mac через OpenCV всегда даёт 1280×720 — ровно как при сборе датасета.

@st.cache_resource(show_spinner=False)
def _mac_camera():
    import cv2
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return cap


def grab_mac_frame():
    """PNG-байты свежего кадра или (None, текст ошибки)."""
    import cv2
    cap = _mac_camera()
    if not cap.isOpened():
        _mac_camera.clear()
        return None, ("Камера Mac не открылась. Запустите сайт из Терминала или VS Code "
                      "(им разрешён доступ к камере) или используйте камеру браузера ниже.")
    frame = None
    for _ in range(6):  # выбрасываем старые кадры из буфера камеры
        ok, f = cap.read()
        if ok:
            frame = f
    if frame is None:
        _mac_camera.clear()
        return None, "Камера Mac не отдала кадр. Нажмите ещё раз."
    ok, png = cv2.imencode(".png", frame)
    return png.tobytes(), None


# ---------- Сбор датасета с ленты ----------

def dataset_counts():
    counts = {}
    for cls in DATASET_CLASSES:
        folder = os.path.join(BELT_DATA_DIR, cls)
        n = 0
        for _, _, files in os.walk(folder):
            n += sum(f.lower().endswith((".png", ".jpg", ".jpeg")) for f in files)
        counts[cls] = n
    return counts


def save_dataset_frame(conveyor_image, cls, item):
    item = re.sub(r"[^\w-]+", "_", item.strip()) or "item"
    folder = os.path.join(BELT_DATA_DIR, cls, item)
    os.makedirs(folder, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = os.path.join(folder, f"{stamp}.png")
    conveyor_image.save(path, format="PNG")
    return path


def render_dataset_sidebar():
    st.markdown('<div class="side-h">Сбор датасета</div>', unsafe_allow_html=True)
    on = st.toggle("📸 Режим сбора датасета", key="collect_mode",
                   help="Снимки с камеры не сортируются, а сохраняются в data/belt для дообучения.")
    if on:
        st.selectbox("Что на ленте", list(DATASET_CLASSES), format_func=DATASET_CLASSES.get,
                     key="collect_class")
        st.text_input("Название предмета (латиницей)", key="collect_item",
                      placeholder="например paper_demo, lid_metal, empty")
        counts = dataset_counts()
        st.caption("Уже снято: " + ", ".join(f"{DATASET_CLASSES[c]} {n}" for c, n in counts.items()))
        st.caption("Потом в терминале: python src/train_belt.py и перезапуск сайта.")
    return on


def load_eval():
    if not os.path.exists(EVAL_PATH):
        return None
    with open(EVAL_PATH, encoding="utf-8") as f:
        return json.load(f)


# ---------- Фото и история ----------

def save_photo(raw, name):
    """Сохраняет копию фото в logs/photos и возвращает путь к ней."""
    os.makedirs(PHOTOS_DIR, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    base, ext = os.path.splitext(name)
    ext = ext.lower() or ".jpg"
    safe = re.sub(r"[^\w.-]+", "_", base) or "photo"
    short_hash = hashlib.md5(raw).hexdigest()[:6]
    path = os.path.join(PHOTOS_DIR, f"{stamp}_{short_hash}_{safe}{ext}")
    with open(path, "wb") as f:
        f.write(raw)
    return path


def load_history_rows():
    if not os.path.exists(HISTORY_PATH):
        return []
    with open(HISTORY_PATH, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return rows[-HISTORY_MAX:]


def init_history():
    if "history" not in st.session_state:
        st.session_state.history = deque(reversed(load_history_rows()), maxlen=HISTORY_MAX)


def add_history(entry):
    st.session_state.history.appendleft(entry)
    os.makedirs(os.path.dirname(HISTORY_PATH), exist_ok=True)

    # Если в старом файле другая шапка (до добавления колонки «путь»),
    # откладываем его в сторону, чтобы таблица не сломалась.
    if os.path.exists(HISTORY_PATH):
        with open(HISTORY_PATH, encoding="utf-8") as f:
            header = next(csv.reader(f), [])
        if header != HISTORY_FIELDS:
            os.replace(HISTORY_PATH, HISTORY_PATH.replace(".csv", "_old.csv"))

    is_new = not os.path.exists(HISTORY_PATH)
    with open(HISTORY_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=HISTORY_FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow(entry)


def load_live_status():
    if not os.path.exists(LIVE_STATUS_PATH):
        return {}
    try:
        with open(LIVE_STATUS_PATH, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}


def update_live_status(**updates):
    """Publishes the latest camera/sorting event for the observer laptop."""
    os.makedirs(os.path.dirname(LIVE_STATUS_PATH), exist_ok=True)
    state = load_live_status()
    state.update(updates)
    state["updated_at"] = datetime.datetime.now().isoformat(timespec="seconds")
    temporary_path = LIVE_STATUS_PATH + ".tmp"
    with open(temporary_path, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False)
    os.replace(temporary_path, LIVE_STATUS_PATH)


@st.fragment(run_every="1s")
def render_observer_monitor():
    """Read-only, auto-refreshing dashboard for a second laptop."""
    state = load_live_status()
    if not state:
        st.info("Ожидаю первый снимок с ноутбука-камеры.")
    else:
        phase = state.get("phase", "idle")
        label = state.get("label", "—")
        confidence = state.get("confidence_percent")
        message = state.get("message", "Ожидание предмета")
        c1, c2 = st.columns(2)
        c1.metric("Последний предмет", label)
        c2.metric("Уверенность модели", f"{confidence:.1f}%" if confidence is not None else "—")
        if phase == "sorting":
            st.warning(f"⚙️ {message}")
        elif phase == "error":
            st.error(message)
        elif phase == "done":
            st.success(message)
        else:
            st.info(message)
        if state.get("updated_at"):
            st.caption(f"Обновлено: {state['updated_at']}")

        photo_path = state.get("photo_path")
        if photo_path and os.path.exists(photo_path):
            st.image(photo_path, caption="Последний снимок с камеры", width=320)

    rows = list(reversed(load_history_rows()))[-10:]
    if rows:
        st.markdown("### Последние распознавания")
        columns = [c for c in ("время", "файл", "результат", "уверенность_%") if c in rows[0]]
        st.dataframe([{c: row.get(c, "") for c in columns} for row in reversed(rows)],
                     width="stretch", hide_index=True)
    else:
        st.caption("История появится после первого снимка.")


# ---------- Arduino ----------

WHERE = {"Plastic": "влево (левый шлагбаум)", "Paper": "вправо (правый шлагбаум)",
         "Metal": "прямо до конца ленты"}


@st.cache_resource(show_spinner="Подключаюсь к Arduino...")
def _connect_bridge():
    # Одно соединение на весь сервер: порт может держать только один процесс
    from arduino_bridge import ArduinoBridge
    bridge = ArduinoBridge()
    ok, reply = bridge.ping()
    if not ok:
        bridge.close()
        raise RuntimeError(f"плата на {bridge.port} не ответила на S ({reply or 'тишина'}). "
                           "Залита ли прошивка arduino/trash_sorter_esp32?")
    return bridge


def get_bridge():
    try:
        bridge = _connect_bridge()
        st.session_state.bridge_error = ""
        return bridge
    except Exception as e:
        st.session_state.bridge_error = str(e)
        return None


def reset_bridge():
    """Сбросить соединение, чтобы следующий вызов подключился заново."""
    try:
        _connect_bridge().close()
    except Exception:
        pass
    _connect_bridge.clear()
    st.session_state.pop("board_cfg", None)


# ---------- Калибровка ленты и шлагбаумов ----------
# Настройки живут в памяти платы (команды G / C), копия для отчёта: arduino/board_config.json

CONFIG_COPY = "arduino/board_config.json"
GATES = {
    "L": {"title": "Левый шлагбаум (пластик)", "home": "lh", "push": "lp", "pass": "ls"},
    "R": {"title": "Правый шлагбаум (бумага)", "home": "rh", "push": "rp", "pass": "rs"},
}
SERVO_ANGLE_MIN = 60
SERVO_ANGLE_MAX = 120
SERVO_HOME_ANGLE = 90
SERVO_ROTATE_90_MS = 333
SERVO_STOP_SETTLE_MS = 500


def calib_msg(text):
    st.session_state.calib_msg = text


def board_call(fn, *args, ok_text=""):
    """Вызов платы с обработкой обрыва связи. Возвращает True при успехе."""
    try:
        ok, reply = fn(*args)
    except Exception as e:
        reset_bridge()
        calib_msg(f"Связь потеряна: {e}")
        return False
    calib_msg(ok_text if ok else f"Плата ответила: {reply or 'тишина'}")
    return ok


def board_config(bridge, refresh=False):
    # Повторяем запрос, если предыдущая попытка не получила CFG: иначе None
    # остаётся в Streamlit session_state и жёлтое сообщение не исчезает.
    if refresh or st.session_state.get("board_cfg") is None:
        try:
            st.session_state.board_cfg = bridge.get_config()
        except Exception:
            st.session_state.board_cfg = None
    return st.session_state.board_cfg


def set_board(bridge, key, value):
    if board_call(bridge.set_config, key, value, ok_text=f"Сохранено в плату: {key} = {value}"):
        cfg = board_config(bridge, refresh=True) or {}
        with open(CONFIG_COPY, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)


def render_belt_calibration(bridge, cfg):
    st.markdown("**🛤 Лента**")
    st.caption("1) Положи предмет под камеру и нажми «Обнулить». "
               "2) Гони ленту кнопками, пока предмет не встанет у левого шлагбаума, нажми «Тут левый». "
               "3) Дальше до правого шлагбаума и до конца ленты.")
    pos = st.session_state.setdefault("belt_pos", 0)

    def drive(n):
        if board_call(bridge.belt, n, ok_text=f"Лента: {n:+d} шагов"):
            st.session_state.belt_pos += n

    for row in ((-500, -100, -10), (10, 100, 500)):
        cols = st.columns(3)
        for col, n in zip(cols, row):
            col.button(f"{n:+d}", key=f"belt_{n}", on_click=drive, args=(n,), width="stretch")

    c1, c2 = st.columns([3, 2])
    custom = c1.number_input("Шагов", value=1000, step=100, key="belt_custom",
                             label_visibility="collapsed")
    c2.button("Ехать", key="belt_go", on_click=drive, args=(int(custom),), width="stretch")

    st.markdown(f"Пройдено от камеры: **{pos} шагов**")
    if st.button("⟲ Обнулить (предмет под камерой)", key="belt_zero", width="stretch"):
        st.session_state.belt_pos = 0
        st.rerun()

    sl, sr = cfg.get("sl", 0), cfg.get("sr", 0)
    c1, c2, c3 = st.columns(3)
    if c1.button("📍 Тут левый", key="mark_sl", width="stretch"):
        set_board(bridge, "sl", pos)
    if c2.button("📍 Тут правый", key="mark_sr", width="stretch"):
        if pos <= sl:
            calib_msg("Сначала отметь левый шлагбаум, правый должен быть дальше него")
        else:
            set_board(bridge, "sr", pos - sl)
    if c3.button("📍 Конец", key="mark_se", width="stretch"):
        if pos <= sl + sr:
            calib_msg("Конец ленты должен быть дальше правого шлагбаума")
        else:
            set_board(bridge, "se", pos - sl - sr)

    cfg = board_config(bridge) or cfg
    st.caption(f"Сейчас в плате: камера → левый **{cfg.get('sl')}**, "
               f"левый → правый **{cfg.get('sr')}**, правый → конец **{cfg.get('se')}** шагов")


def render_gate_calibration(bridge, cfg):
    st.markdown("**🚧 Шлагбаумы**")
    gate = st.radio("Какой", list(GATES), format_func=lambda g: GATES[g]["title"],
                    key="calib_gate", horizontal=True)
    g = GATES[gate]
    key = f"gate_angle_{gate}"
    if key not in st.session_state:
        st.session_state[key] = int(cfg.get(g["home"], SERVO_HOME_ANGLE))
    st.session_state[key] = max(SERVO_ANGLE_MIN, min(SERVO_ANGLE_MAX, int(st.session_state[key])))

    def send(angle):
        board_call(bridge.move, gate, angle,
                   ok_text=f"{gate}: команда профиля {angle} выполнена")

    st.slider("Профиль направления (условное значение)", SERVO_ANGLE_MIN, SERVO_ANGLE_MAX, key=key,
              help=("Это не заданный угол серво. Значение выше исходного выбирает одно направление, "
                    "ниже — обратное. Один импульс длится 333 мс и останавливается; фактический "
                    "поворот около 90° — оценка по вашему замеру."))

    def nudge(d):
        st.session_state[key] = max(SERVO_ANGLE_MIN, min(SERVO_ANGLE_MAX, st.session_state[key] + d))

    cols = st.columns(4)
    for col, d in zip(cols, (-10, -1, 1, 10)):
        col.button(f"{d:+d}", key=f"nudge_{gate}_{d}", on_click=nudge, args=(d,), width="stretch")

    c1, c2, c3, c4 = st.columns(4)

    def save_home():
        # Сначала отменяем возможный предыдущий импульс относительно старого home.
        send(int(cfg.get(g["home"], SERVO_HOME_ANGLE)))
        set_board(bridge, g["home"], int(st.session_state[key]))

    def save_profile(config_key):
        set_board(bridge, config_key, int(st.session_state[key]))

    def test_profile(angle, hold_ms):
        home_angle = int(cfg.get(g["home"], SERVO_HOME_ANGLE))
        send(angle)
        if hold_ms:
            time.sleep(hold_ms / 1000)
        send(home_angle)

    c1.button("⌂ Сохранить исходное", key=f"set_home_{gate}", on_click=save_home, width="stretch")
    c2.button("👋 Толчок", key=f"set_push_{gate}", on_click=save_profile,
              args=(g["push"],), width="stretch")
    c3.button("✅ Пропуск", key=f"set_pass_{gate}", on_click=save_profile,
              args=(g["pass"],), width="stretch")
    c4.button("↻ Проверить выбранное", key=f"test_selected_{gate}", on_click=test_profile,
              args=(int(st.session_state[key]), 0), width="stretch")

    cfg = board_config(bridge) or cfg
    home, push, pas = cfg.get(g["home"]), cfg.get(g["push"]), cfg.get(g["pass"])
    st.caption(f"В плате: исходный профиль **{home}**, толчок **{push}**, пропуск **{pas}**. "
               f"Выше/ниже исходного профиля задаёт направление; каждый ход — {SERVO_ROTATE_90_MS} мс, "
               f"затем стоп на {SERVO_STOP_SETTLE_MS} мс. Возврат использует обратный импульс такой же длительности.")

    def timing_input(config_key, label, default, minimum, maximum, step, help_text):
        state_key = f"servo_{config_key}_ms"
        if state_key not in st.session_state:
            st.session_state[state_key] = int(cfg.get(config_key, default))

        def save_timing():
            set_board(bridge, config_key, int(st.session_state[state_key]))

        st.number_input(
            label, min_value=minimum, max_value=maximum, step=step,
            key=state_key, on_change=save_timing, help=help_text,
        )

    timing_input(
        "pld", "Пауза прохода левого шлагбаума, мс", 1000, 0, 5000, 100,
        "Сколько подождать после движения ленты, прежде чем закрывать левый проход.",
    )
    timing_input(
        "prd", "Пауза прохода правого шлагбаума, мс", 1000, 0, 5000, 100,
        "Сколько подождать после движения ленты, прежде чем закрывать правый проход.",
    )

    t1, t2 = st.columns(2)

    t1.button("▶ Тест толчка", key=f"test_push_{gate}", on_click=test_profile,
              args=(push, 0), width="stretch")
    pass_delay_key = "pld" if gate == "L" else "prd"
    t2.button("▶ Тест пропуска", key=f"test_pass_{gate}", on_click=test_profile,
              args=(pas, cfg.get(pass_delay_key, 1000)), width="stretch")


def render_calibration(bridge):
    with st.expander("🔧 Калибровка ленты и шлагбаумов"):
        cfg = board_config(bridge)
        if cfg is None:
            st.warning("Не удалось прочитать настройки платы. Нажми «Переподключить / сбросить заслонку» "
                       "или проверь соединение ESP32 по Wi‑Fi.")
            return
        render_belt_calibration(bridge, cfg)
        st.divider()
        render_gate_calibration(bridge, cfg)
        st.divider()
        st.markdown("**▶ Полный прогон**")
        st.caption("Предмет под камерой, лента и шлагбаумы отработают как при настоящей сортировке.")
        cols = st.columns(3)
        for col, (label, title) in zip(cols, [("Plastic", "Пластик"), ("Paper", "Бумага"),
                                              ("Metal", "Металл")]):
            if col.button(title, key=f"run_{label}", width="stretch"):
                with st.spinner(f"{title}: лента и шлагбаумы работают..."):
                    board_call(bridge.sort, label, ok_text=f"{title}: готово ✅")
                st.session_state.belt_pos = 0
        if st.session_state.get("calib_msg"):
            st.caption(st.session_state.calib_msg)


def handle_new_photo(label, conf, source_name, raw, use_arduino):
    """Один раз на каждое новое фото: сохраняет копию, пишет в историю, при необходимости шлёт в Arduino."""
    confident = conf >= THRESHOLD
    note = ""
    result = title_of(label) if confident else "Не уверен"
    photo_path = save_photo(raw, source_name)
    add_history({
        "время": datetime.datetime.now().strftime("%H:%M:%S"),
        "файл": source_name,
        "результат": result,
        "уверенность_%": round(conf * 100, 1),
        "путь": photo_path,
    })
    update_live_status(
        phase="ready", label=result, confidence_percent=round(conf * 100, 1),
        message=f"Распознано: {result}", photo_path=photo_path,
    )

    if use_arduino:
        if not confident:
            note = "Не отправлено: модель не уверена"
            update_live_status(phase="skipped", message=note)
        elif label == "Background":
            note = "Не отправлено: это не мусор"
            update_live_status(phase="skipped", message=note)
        else:
            bridge = get_bridge()
            if bridge is None:
                note = "Arduino не подключена: " + st.session_state.get("bridge_error", "")
                update_live_status(phase="error", message=note)
            else:
                try:
                    update_live_status(phase="sorting", message=f"Сортируется: {result}")
                    with st.spinner(f"Лента везёт предмет: {WHERE[label]}..."):
                        ok, msg = bridge.sort(label)
                    note = (f"Предмет отсортирован: {WHERE[label]} ✅" if ok
                            else f"Ошибка Arduino: {msg}")
                    update_live_status(phase="done" if ok else "error", message=note)
                except Exception as e:
                    reset_bridge()
                    note = f"Связь с Arduino потеряна: {e}"
                    update_live_status(phase="error", message=note)
    return note


# ---------- Матрица и метрики ----------

def class_metrics(cm):
    n = len(cm)
    rows = []
    for i in range(n):
        tp = cm[i][i]
        fp = sum(cm[r][i] for r in range(n)) - tp
        fn = sum(cm[i]) - tp
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        rows.append({"precision": prec, "recall": rec, "f1": f1, "n": sum(cm[i])})
    return rows


def metrics_df(names, cm):
    rows = []
    for name, m in zip(names, class_metrics(cm)):
        rows.append({
            "класс": title_of(name),
            "precision": round(m["precision"], 3),
            "recall": round(m["recall"], 3),
            "F1": round(m["f1"], 3),
            "образцов": m["n"],
        })
    return pd.DataFrame(rows)


def render_cm_html(names, cm):
    max_val = max(max(row) for row in cm) or 1
    head = "<tr><th></th>" + "".join(f"<th>{title_of(n)}</th>" for n in names) + "</tr>"
    body = ""
    for i, true_name in enumerate(names):
        cells = ""
        for j in range(len(names)):
            v = cm[i][j]
            alpha = v / max_val
            bg = f"rgba(31,122,77,{alpha * 0.85:.2f})"
            color = "#ffffff" if alpha > 0.5 else "#0f172a"
            weight = 700 if i == j else 400
            cells += (f'<td style="background:{bg}; color:{color}; '
                      f'font-weight:{weight};">{v}</td>')
        body += f'<tr><th class="row">{title_of(true_name)}</th>{cells}</tr>'
    return f'<table class="cm-table"><thead>{head}</thead><tbody>{body}</tbody></table>'


# ---------- Интерфейс ----------

def render_hero():
    st.markdown(
        '<div class="hero">'
        '<h1>♻️ Сортировка отходов</h1>'
        '<p>Загрузите фото предмета или сделайте снимок. '
        'Модель подскажет, в какой контейнер его сдать.</p>'
        '<div class="chips">'
        '<span class="chip">🧠 MobileNetV2</span>'
        f'<span class="chip">🎯 Порог {THRESHOLD:.0%}</span>'
        '<span class="chip">⚡ Результат за секунду</span>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )


def render_sidebar(labels):
    with st.sidebar:
        st.markdown('<div class="side-h">О модели</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="side-text">'
            'MobileNetV2 с дообучением. Обучение на датасете TrashNet '
            'и фотографиях, снятых для проекта.<br><br>'
            f'Если уверенность ниже {THRESHOLD:.0%}, результат не показывается, '
            'и приложение пишет «Не уверен».'
            '</div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="side-h">Классы</div>', unsafe_allow_html=True)
        for name in labels:
            info = CLASS_INFO.get(name, {"title": name, "hint": "", "color": "#94a3b8"})
            st.markdown(
                f'<div class="side-item">'
                f'<span class="dot" style="background:{info["color"]};"></span>'
                f'<div>{info["title"]}<small>{info["hint"]}</small></div>'
                '</div>',
                unsafe_allow_html=True,
            )

        st.markdown('<div class="side-h">Как пользоваться</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="side-text">'
            'Загрузите фото или сделайте снимок предмета крупным планом, '
            'на светлом фоне. Чем ближе предмет и лучше свет, тем точнее результат.'
            '</div>',
            unsafe_allow_html=True,
        )

        render_dataset_sidebar()

        st.markdown('<div class="side-h">Arduino</div>', unsafe_allow_html=True)
        use_arduino = st.toggle(
            "Отправлять в контейнер", value=True,
            help="ESP32 подключается по Wi-Fi через SORTER_HOST или по USB, если адрес не задан.",
        )
        if use_arduino:
            bridge = get_bridge()
            if bridge is not None:
                st.success(f"Arduino подключена: {bridge.port}", icon="🔌")
            else:
                st.error(f"Arduino не подключена: {st.session_state.bridge_error}", icon="⚠️")
            if st.button("Переподключить / сбросить заслонку", width="stretch"):
                reset_bridge()
                st.rerun()
            st.caption("Пластик → левый шлагбаум, бумага → правый, металл → до конца ленты. «Не мусор» не отправляется.")
            if bridge is not None:
                render_calibration(bridge)
    return use_arduino


def render_result(label, conf):
    info = CLASS_INFO.get(label, {"title": label, "color": "#94a3b8", "icon": "❔", "tip": ""})

    if conf < THRESHOLD:
        st.markdown(
            '<div class="card" style="border-left: 5px solid #d4a017;">'
            '<div class="label">Модель не уверена</div>'
            '<div class="result-head"><div class="result-icon">🤔</div>'
            '<div class="result-name">Не уверен</div></div>'
            f'<div class="muted">Похоже на «{info["title"]}», но уверенность {conf:.0%}.</div>'
            '<div class="tip">Сними предмет крупнее и на светлом фоне, затем попробуй ещё раз.</div>'
            '</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="card" style="border-left: 5px solid {info["color"]};">'
            '<div class="label">Результат</div>'
            f'<div class="result-head"><div class="result-icon">{info["icon"]}</div>'
            f'<div class="result-name">{info["title"]}</div></div>'
            f'<span class="conf-badge" style="background:{info["color"]}1a; color:{info["color"]};">'
            f'Уверенность {conf:.1%}</span>'
            f'<div class="tip">{info["tip"]}</div>'
            '</div>',
            unsafe_allow_html=True,
        )


def render_probs(labels, probs):
    rows = []
    for i, name in enumerate(labels):
        info = CLASS_INFO.get(name, {"title": name, "color": "#2563eb"})
        p = float(probs[i])
        rows.append(
            '<div class="prob-row">'
            f'<div class="prob-name">{info["title"]}</div>'
            f'<div class="prob-track"><div class="prob-fill" '
            f'style="width:{p * 100:.1f}%; background:{info["color"]};"></div></div>'
            f'<div class="prob-val">{p:.1%}</div>'
            '</div>'
        )
    st.markdown(
        '<div class="card"><div class="label">Вероятности по классам</div>'
        + "".join(rows) + '</div>',
        unsafe_allow_html=True,
    )


def render_history_tab():
    if not st.session_state.history:
        st.info("Пока нет проверок. Загрузи фото на вкладке «Распознавание».")
        return

    rows = list(st.session_state.history)
    st.caption(f"Последние {HISTORY_MAX} проверок, новые сверху. Выбери файл ниже, чтобы открыть фото.")

    view = pd.DataFrame(rows).drop(columns=["путь"], errors="ignore")
    # Старые строки читаются из CSV как текст, новые приходят числом: приводим к одному типу
    if "уверенность_%" in view:
        view["уверенность_%"] = pd.to_numeric(view["уверенность_%"], errors="coerce")
    st.dataframe(view, width="stretch", hide_index=True)

    # Подпись с временем, чтобы одинаковые имена файлов не путались
    options = {f'{r.get("время", "")} · {r.get("файл", "")}': r.get("путь") for r in rows}
    choice = st.selectbox("Открыть фото", list(options.keys()))
    path = options[choice]

    if path and os.path.exists(path):
        col_photo, col_info = st.columns([1, 1], gap="large")
        with col_photo:
            st.image(path, caption=os.path.basename(path), width="stretch")
        with col_info:
            row = next(r for r in rows if r.get("путь") == path)
            st.markdown(
                '<div class="card">'
                f'<div class="label">Результат</div>'
                f'<div class="result-name">{row.get("результат", "")}</div>'
                f'<div class="muted" style="margin-top:0.6rem;">'
                f'Уверенность: {row.get("уверенность_%", "")}%<br>'
                f'Время: {row.get("время", "")}</div>'
                '</div>',
                unsafe_allow_html=True,
            )
    else:
        st.caption("Фото не найдено на диске. Возможно, это старая запись до сохранения фото.")


def render_quality_tab():
    ev = load_eval()
    if ev is None:
        st.info("Результатов ещё нет. Запусти src/evaluate.py, он создаст models/eval_results.json.")
        return

    names = ev["labels"]
    st.caption("Строки — что было на фото, столбцы — что ответила модель.")
    for key, heading in [("test", "Свои фото (тест)"), ("val", "TrashNet (валидация)")]:
        part = ev.get("splits", {}).get(key)
        st.markdown(f'<div class="label">{heading}</div>', unsafe_allow_html=True)
        if not part:
            st.caption("Нет данных. Добавь фото в data/raw и запусти split_dataset.py и evaluate.py.")
            continue
        c1, c2 = st.columns(2)
        c1.metric("Точность", f"{part['accuracy']:.1%}")
        c2.metric("Образцов", part["n"])
        st.markdown(render_cm_html(names, part["matrix"]), unsafe_allow_html=True)
        st.dataframe(metrics_df(names, part["matrix"]), width="stretch", hide_index=True)


if st.query_params.get("mode") == "monitor":
    st.markdown(CSS, unsafe_allow_html=True)
    st.title("Наблюдение за сортировкой")
    st.caption("Режим только для просмотра. Камера и управление лентой остаются на первом ноутбуке.")
    render_observer_monitor()
    st.stop()


st.markdown(CSS, unsafe_allow_html=True)

model, labels = load_model()
init_history()
use_arduino = render_sidebar(labels)
render_hero()

tab_main, tab_history, tab_quality, tab_results = st.tabs(
    ["♻️ Распознавание", "🕘 История", "📊 Качество модели", "🏆 Результаты"]
)

# ----- Распознавание -----
with tab_main:
    tab_camera, tab_upload = st.tabs(["📸 Сделать снимок", "📁 Загрузить фото"])
    with tab_upload:
        uploaded = st.file_uploader("Выберите JPG или PNG", type=["jpg", "jpeg", "png"],
                                    label_visibility="collapsed")
    with tab_camera:
        st.caption("Снимок делает камера Mac напрямую, в том же виде, на каком училась модель "
                   "(1280×720, зона ленты). Перед снимком уберите руки из кадра.")
        c1, c2 = st.columns([3, 1])
        if c1.button("📸 Снимок с камеры Mac", type="primary", width="stretch"):
            shot, err = grab_mac_frame()
            if shot is None:
                st.error(err)
            else:
                st.session_state.mac_shot = shot
        if c2.button("Очистить", width="stretch"):
            st.session_state.pop("mac_shot", None)
        # Камеру браузера убрали: она отдаёт вертикальный кадр и путает рамку ленты.
        camera = None

    mac_shot = st.session_state.get("mac_shot")
    if mac_shot is not None:
        camera = io.BytesIO(mac_shot)  # дальше снимок обрабатывается как кадр с камеры
    source = camera or uploaded

    if source is None:
        st.markdown(
            '<div class="card muted" style="text-align:center; padding:2.5rem 1rem;">'
            '🗑️ Выберите фото или сделайте снимок, чтобы начать.</div>',
            unsafe_allow_html=True,
        )
    else:
        raw = source.getvalue()
        frame = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
        is_camera = camera is not None
        source_name = "камера.png" if is_camera else uploaded.name
        key = source_name + hashlib.md5(raw).hexdigest()
        img = crop_conveyor(frame) if is_camera else frame

        if is_camera and frame.width < frame.height * 1.3:
            # Рамка ленты (CONVEYOR_ROI) подобрана для горизонтального кадра 16:9.
            st.warning(f"Кадр с камеры вертикальный ({frame.width}×{frame.height}), рамка ленты ляжет "
                       "не туда. Разверни окно браузера на весь экран, обнови страницу (⌘R) "
                       "и сделай снимок заново. Этот кадр не сохранён и не распознаётся.")
            st.image(frame, caption="Что пришло с камеры", width=300)
        elif is_camera and st.session_state.get("collect_mode"):
            cls = st.session_state.get("collect_class", "Background")
            item = st.session_state.get("collect_item", "") or ("empty" if cls == "Background" else "item")
            if st.session_state.get("collect_last_key") != key:
                st.session_state.collect_last_key = key
                st.session_state.collect_last_path = save_dataset_frame(img, cls, item)
            st.image(img, caption="Сохранено в датасет (так кадр увидит модель)", width="stretch")
            st.success(f"📸 {DATASET_CLASSES[cls]} / {item}: {st.session_state.collect_last_path}. "
                       "Сдвинь или поверни предмет и нажми Clear photo → Take Photo.")
        elif is_camera and BELT_MODEL:
            # Модель доучена на кадрах с ленты: смотрит на целый кадр и на увеличенные куски.
            label, conf, probs, box = classify_belt(model, labels, img)
            preview = io.BytesIO()
            img.save(preview, format="PNG")
            if st.session_state.get("last_key") != key:
                st.session_state.last_key = key
                st.session_state.last_note = handle_new_photo(
                    label, conf, source_name, preview.getvalue(), use_arduino)

            col_img, col_res = st.columns([1, 1], gap="large")
            with col_img:
                shown = img.copy()
                if box != (0, 0, *img.size):
                    ImageDraw.Draw(shown).rectangle(box, outline=(220, 38, 38), width=4)
                st.image(shown, caption="Кадр ленты; красная рамка — где модель нашла предмет",
                         width="stretch")
            with col_res:
                render_result(label, conf)
                if use_arduino and st.session_state.get("last_note"):
                    st.markdown(
                        f'<div class="card muted">🔌 {st.session_state.last_note}</div>',
                        unsafe_allow_html=True,
                    )
                render_probs(labels, probs)
        elif is_camera:
            st.image(img, caption="Кадр для модели: только зона конвейера", width="stretch")
            calibrated_this_frame = st.session_state.get("belt_reference_set_key") == key
            if st.button("Сохранить этот кадр как пустой конвейер", key="save_empty_belt"):
                save_empty_belt_reference(img)
                st.session_state.belt_reference_set_key = key
                st.success("Фон конвейера сохранён. Уберите предметы и сделайте новый снимок для сортировки.")
            elif calibrated_this_frame:
                st.info("Пустой фон сохранён. Сделайте новый снимок с предметом на конвейере.")
            elif not os.path.exists(EMPTY_BELT_PATH):
                st.warning("Сначала сфотографируйте пустой конвейер и нажмите «Сохранить этот кадр как пустой конвейер». Это не даст ленте распознаваться как пластик.")
            else:
                model_img, empty_message = isolate_object_from_belt(img)
                if model_img is None:
                    st.info(empty_message)
                    if st.session_state.get("last_key") != key:
                        st.session_state.last_key = key
                        st.session_state.last_note = empty_message
                        preview = io.BytesIO()
                        img.save(preview, format="PNG")
                        photo_path = save_photo(preview.getvalue(), source_name)
                        update_live_status(
                            phase="skipped", label="Пустой конвейер", confidence_percent=None,
                            message=empty_message, photo_path=photo_path,
                        )
                    label, conf = "Background", 1.0
                    probs = np.zeros(len(labels), dtype=np.float32)
                    if "Background" in labels:
                        probs[labels.index("Background")] = 1.0
                else:
                    # Белый фон вместо рисунка ленты: классификатор видит предмет, а не конвейер.
                    model_img = model_img.resize((IMG_SIZE, IMG_SIZE))
                    x = np.asarray(model_img, dtype=np.float32)
                    probs = model.predict(x[None], verbose=0)[0]
                    idx = int(np.argmax(probs))
                    label, conf = labels[idx], float(probs[idx])
                    preview = io.BytesIO()
                    img.save(preview, format="PNG")
                    if st.session_state.get("last_key") != key:
                        st.session_state.last_key = key
                        st.session_state.last_note = handle_new_photo(
                            label, conf, source_name, preview.getvalue(), use_arduino)

                col_img, col_res = st.columns([1, 1], gap="large")
                with col_img:
                    st.image(model_img if model_img is not None else img,
                             caption="Изображение, переданное модели" if model_img is not None else "Конвейер без предмета",
                             width="stretch")
                with col_res:
                    render_result(label, conf)
                    if use_arduino and st.session_state.get("last_note"):
                        st.markdown(
                            f'<div class="card muted">🔌 {st.session_state.last_note}</div>',
                            unsafe_allow_html=True,
                        )
                    render_probs(labels, probs)
        else:
            # Загруженные пользователем фото остаются без обрезки и вычитания фона.
            x = np.array(img.resize((IMG_SIZE, IMG_SIZE)), dtype=np.float32)
            probs = model.predict(x[None], verbose=0)[0]
            idx = int(np.argmax(probs))
            label, conf = labels[idx], float(probs[idx])

            if st.session_state.get("last_key") != key:
                st.session_state.last_key = key
                st.session_state.last_note = handle_new_photo(
                    label, conf, source_name, raw, use_arduino)

            col_img, col_res = st.columns([1, 1], gap="large")
            with col_img:
                st.image(img, caption="Ваше фото", width="stretch")
            with col_res:
                render_result(label, conf)
                if use_arduino and st.session_state.get("last_note"):
                    st.markdown(
                        f'<div class="card muted">🔌 {st.session_state.last_note}</div>',
                        unsafe_allow_html=True,
                    )
                render_probs(labels, probs)

# ----- История -----
with tab_history:
    render_history_tab()

# ----- Качество модели -----
with tab_quality:
    render_quality_tab()

# ----- Результаты -----
with tab_results:
    render_results_tab()

