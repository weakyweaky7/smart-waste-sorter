"""
Наклейка на коробку стенда: QR «подключиться к Wi-Fi» + QR «открыть мониторинг».
Результат: ~/Desktop/Trash Sorter QR/ (наклейка A6 и A5 для печати, отдельные QR-коды).

  python src/make_qr_sticker.py
"""
import io
from pathlib import Path

import segno
from PIL import Image, ImageDraw, ImageFont

import os

# Данные берутся из переменных окружения, чтобы не хранить пароль в коде:
#   QR_WIFI_SSID=... QR_WIFI_PASS=... QR_SITE_URL=... python src/make_qr_sticker.py
SSID = os.environ.get("QR_WIFI_SSID", "YOUR_WIFI_NAME")
PASSWORD = os.environ.get("QR_WIFI_PASS", "YOUR_WIFI_PASSWORD")
# Имя Mac в локальной сети (scutil --get LocalHostName) — не меняется вместе с IP-адресом
SITE_URL = os.environ.get("QR_SITE_URL", "http://YOUR-MAC.local:8501/?mode=monitor")

OUT = Path.home() / "Desktop" / "Trash Sorter QR"
FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"
FONT_BOLD = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"

GREEN = (22, 101, 52)
GREEN_LIGHT = (220, 239, 226)
YELLOW = (250, 204, 21)
INK = (30, 30, 30)
GREY = (90, 90, 90)


def wifi_payload(ssid, password):
    esc = lambda s: "".join("\\" + c if c in '\\;,:"' else c for c in s)
    return f"WIFI:T:WPA;S:{esc(ssid)};P:{esc(password)};;"


def qr_image(data, px):
    buf = io.BytesIO()
    segno.make(data, error="h").save(buf, kind="png", scale=20, border=2)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB").resize((px, px), Image.NEAREST)


def font(size, bold=False):
    return ImageFont.truetype(FONT_BOLD if bold else FONT, size)


def centered(draw, y, text, f, fill, width):
    w = draw.textlength(text, font=f)
    draw.text(((width - w) / 2, y), text, font=f, fill=fill)


def chip(d, x, y, w, h, fill, text, f, s):
    d.rounded_rectangle((x, y, x + w, y + h), radius=int(18 * s), fill=fill)
    d.text((x + (w - d.textlength(text, font=f)) / 2, y + (h - f.size) / 2 - int(4 * s)), text, font=f, fill="white")


def sticker(width, height):
    s = width / 1240  # всё считаем от A6 при 300 dpi
    img = Image.new("RGB", (width, height), "white")
    d = ImageDraw.Draw(img)

    # Шапка в цветах ленты
    head = int(250 * s)
    d.rectangle((0, 0, width, head), fill=GREEN)
    stripe = int(26 * s)
    for i in range(0, width, stripe * 2):
        d.rectangle((i, head, i + stripe, head + int(18 * s)), fill=YELLOW)
        d.rectangle((i + stripe, head, i + 2 * stripe, head + int(18 * s)), fill=INK)
    centered(d, int(45 * s), "Smart Waste Sorting", font(int(88 * s), True), "white", width)
    centered(d, int(152 * s), "камера → нейросеть → ESP32 → конвейер", font(int(44 * s)), "white", width)

    # Два QR в ряд, заголовок шага по центру над каждым
    qr_px = int(480 * s)
    gap = (width - 2 * qr_px) // 3
    top = head + int(170 * s)
    cards = [
        ("1", "Wi-Fi", qr_image(wifi_payload(SSID, PASSWORD), qr_px),
         [f"сеть: {SSID}", f"пароль: {PASSWORD}"]),
        ("2", "Мониторинг", qr_image(SITE_URL, qr_px),
         ["результат в реальном", "времени"]),
    ]
    for k, (num, title, qr, notes) in enumerate(cards):
        x = gap + k * (qr_px + gap)
        tf, nf = font(int(54 * s), True), font(int(50 * s), True)
        r = int(36 * s)
        label_w = 2 * r + int(18 * s) + d.textlength(title, font=tf)
        lx, ly = x + (qr_px - label_w) / 2, top - int(110 * s)
        d.ellipse((lx, ly, lx + 2 * r, ly + 2 * r), fill=GREEN)
        d.text((lx + r - d.textlength(num, font=nf) / 2, ly + int(8 * s)), num, font=nf, fill="white")
        d.text((lx + 2 * r + int(18 * s), ly + int(6 * s)), title, font=tf, fill=INK)
        pad = int(16 * s)
        d.rounded_rectangle((x - pad, top - pad, x + qr_px + pad, top + qr_px + pad),
                            radius=int(26 * s), fill=GREEN_LIGHT)
        img.paste(qr, (x, top))
        for j, line in enumerate(notes):
            lf = font(int(38 * s))
            d.text((x + (qr_px - d.textlength(line, font=lf)) / 2, top + qr_px + int(34 * s) + j * int(50 * s)),
                   line, font=lf, fill=GREY)

    y = top + qr_px + int(170 * s)
    centered(d, y, "Наведи обычную камеру телефона на QR: сначала 1, потом 2",
             font(int(34 * s)), INK, width)

    # Схема сортировки
    y += int(95 * s)
    d.line((int(60 * s), y, width - int(60 * s), y), fill=GREEN_LIGHT, width=int(4 * s))
    y += int(35 * s)
    centered(d, y, "Куда едет мусор", font(int(44 * s), True), INK, width)
    y += int(85 * s)
    cw, ch, cg = int(340 * s), int(110 * s), int(30 * s)
    x0 = (width - 3 * cw - 2 * cg) // 2
    items = [((217, 119, 6), "Пластик", "левый шлагбаум"),
             ((37, 99, 235), "Бумага", "правый шлагбаум"),
             ((100, 116, 139), "Металл", "конец ленты")]
    for k, (col, name, where) in enumerate(items):
        cx = x0 + k * (cw + cg)
        chip(d, cx, y, cw, ch, col, name, font(int(46 * s), True), s)
        wf = font(int(32 * s))
        d.text((cx + (cw - d.textlength(where, font=wf)) / 2, y + ch + int(18 * s)), where, font=wf, fill=GREY)

    return img


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    qr_image(wifi_payload(SSID, PASSWORD), 1000).save(OUT / "qr_wifi.png")
    qr_image(SITE_URL, 1000).save(OUT / "qr_monitoring.png")
    a6 = sticker(1240, 1748)                       # A6 = 105×148 мм при 300 dpi
    a6.save(OUT / "sticker_A6.png", dpi=(300, 300))
    a6.save(OUT / "sticker_A6.pdf", resolution=300)
    a5 = sticker(1748, 2480)                       # A5 = 148×210 мм при 300 dpi
    a5.save(OUT / "sticker_A5.pdf", resolution=300)
    print(f"Готово: {OUT}")
    print("Wi-Fi QR:", wifi_payload(SSID, PASSWORD))
    print("Сайт QR: ", SITE_URL)


if __name__ == "__main__":
    main()


# ---------- Квадратная наклейка на крышку коробки ----------

def sticker_square(px):
    """Квадратная наклейка. px — сторона в пикселях (16 см при 300 dpi = 1890)."""
    s = px / 1890
    img = Image.new("RGB", (px, px), "white")
    d = ImageDraw.Draw(img)

    head = int(300 * s)
    d.rounded_rectangle((0, 0, px, head), radius=int(60 * s), fill=GREEN,
                        corners=(True, True, False, False))
    stripe = int(34 * s)
    for i in range(0, px, stripe * 2):
        d.rectangle((i, head, i + stripe, head + int(22 * s)), fill=YELLOW)
        d.rectangle((i + stripe, head, i + 2 * stripe, head + int(22 * s)), fill=INK)
    centered(d, int(60 * s), "Smart Waste Sorting", font(int(124 * s), True), "white", px)
    centered(d, int(205 * s), "камера → нейросеть → ESP32 → конвейер", font(int(58 * s)), "white", px)

    qr_px = int(640 * s)
    gap = (px - 2 * qr_px) // 3
    top = head + int(200 * s)
    cards = [("1", "Wi-Fi", qr_image(wifi_payload(SSID, PASSWORD), qr_px),
              [f"сеть: {SSID}", f"пароль: {PASSWORD}"]),
             ("2", "Мониторинг", qr_image(SITE_URL, qr_px),
              ["результат", "в реальном времени"])]
    for k, (num, title, qr, notes) in enumerate(cards):
        x = gap + k * (qr_px + gap)
        tf, nf = font(int(72 * s), True), font(int(64 * s), True)
        r = int(46 * s)
        label_w = 2 * r + int(22 * s) + d.textlength(title, font=tf)
        lx, ly = x + (qr_px - label_w) / 2, top - int(135 * s)
        d.ellipse((lx, ly, lx + 2 * r, ly + 2 * r), fill=GREEN)
        d.text((lx + r - d.textlength(num, font=nf) / 2, ly + int(10 * s)), num, font=nf, fill="white")
        d.text((lx + 2 * r + int(22 * s), ly + int(6 * s)), title, font=tf, fill=INK)
        pad = int(20 * s)
        d.rounded_rectangle((x - pad, top - pad, x + qr_px + pad, top + qr_px + pad),
                            radius=int(32 * s), fill=GREEN_LIGHT)
        img.paste(qr, (x, top))
        for j, line in enumerate(notes):
            lf = font(int(48 * s))
            d.text((x + (qr_px - d.textlength(line, font=lf)) / 2, top + qr_px + int(42 * s) + j * int(62 * s)),
                   line, font=lf, fill=GREY)

    y = top + qr_px + int(205 * s)
    centered(d, y, "Наведи камеру телефона на QR: сначала 1, потом 2", font(int(46 * s)), INK, px)

    y += int(100 * s)
    cw, ch, cg = int(520 * s), int(120 * s), int(40 * s)
    x0 = (px - 3 * cw - 2 * cg) // 2
    for k, (col, name, where) in enumerate([((217, 119, 6), "Пластик", "левый шлагбаум"),
                                             ((37, 99, 235), "Бумага", "правый шлагбаум"),
                                             ((100, 116, 139), "Металл", "конец ленты")]):
        cx = x0 + k * (cw + cg)
        chip(d, cx, y, cw, ch, col, name, font(int(60 * s), True), s)
        wf = font(int(40 * s))
        d.text((cx + (cw - d.textlength(where, font=wf)) / 2, y + ch + int(16 * s)), where, font=wf, fill=GREY)

    d.rounded_rectangle((2, 2, px - 3, px - 3), radius=int(60 * s), outline=GREEN, width=int(8 * s))
    return img


def make_square(cm=16):
    px = round(cm / 2.54 * 300)
    sq = sticker_square(px)
    sq.save(OUT / f"lid_sticker_{cm}cm.png", dpi=(300, 300))
    W, H = 2480, 3508                         # A4, 300 dpi
    page = Image.new("RGB", (W, H), "white")
    x, y = (W - px) // 2, int(1.5 / 2.54 * 300)
    page.paste(sq, (x, y))
    d = ImageDraw.Draw(page)
    for x0, y0, x1, y1 in [(x, y - 1, x + px, y - 1), (x, y + px, x + px, y + px),
                           (x - 1, y, x - 1, y + px), (x + px, y, x + px, y + px)]:
        if y0 == y1:
            for t in range(x0, x1, 40): d.line((t, y0, min(t + 20, x1), y0), fill=(150, 150, 150), width=3)
        else:
            for t in range(y0, y1, 40): d.line((x0, t, x0, min(t + 20, y1)), fill=(150, 150, 150), width=3)
    d.text((x, y + px + 40), f"Наклейка {cm}×{cm} см. Печать 100%, без масштабирования. Резать по пунктиру.",
           font=font(42), fill=GREY)
    page.save(OUT / f"print_A4_lid_{cm}x{cm}cm.pdf", resolution=300)
    return sq
