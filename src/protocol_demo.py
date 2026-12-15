"""
Демонстрация протокола Mac ↔ Arduino без платы.
Использует настоящий класс ArduinoBridge из arduino_bridge.py,
но вместо последовательного порта подставляет виртуальную плату.
Результат: logs/protocol_demo.txt
"""
from pathlib import Path

from arduino_bridge import ArduinoBridge
from predict_utils import ROOT, collect, load_model

THRESHOLD = 0.6
OUT = ROOT / "logs" / "protocol_demo.txt"


class FakeSerial:
    """Имитирует плату: P/A/M/S → READY, D → DONE, остальное → ERR."""
    RESP = {"P": "READY", "A": "READY", "M": "READY", "D": "DONE", "S": "READY"}

    def __init__(self):
        self.timeout = 3
        self._buf = b""
        self.log = []

    def reset_input_buffer(self):
        self._buf = b""

    def write(self, data):
        cmd = data.decode()
        resp = self.RESP.get(cmd, "ERR")
        self.log.append((cmd, resp))
        self._buf = (resp + "\n").encode()
        return len(data)

    def flush(self):
        pass

    def readline(self):
        out, self._buf = self._buf, b""
        return out

    def close(self):
        pass


def make_bridge():
    bridge = ArduinoBridge.__new__(ArduinoBridge)
    bridge.ser = FakeSerial()
    return bridge


def main():
    model, labels = load_model()
    probs, y, paths = collect(model, "test", labels)
    bridge = make_bridge()

    lines = []
    stats = {"всего": len(y), "отправлено": 0, "верный_контейнер": 0,
             "ошибочный_контейнер": 0, "не_уверен": 0, "не_мусор": 0}

    for p, true_idx, path in zip(probs, y, paths):
        pred_idx = int(p.argmax())
        conf = float(p[pred_idx])
        true_name = labels[true_idx]
        pred_name = labels[pred_idx]
        file_name = f"{Path(path).parent.name}/{Path(path).name}"
        head = f"{file_name} | истина: {true_name} | модель: {pred_name} {conf:.0%}"

        if conf < THRESHOLD:
            stats["не_уверен"] += 1
            lines.append(f"{head} → не отправлено (не уверен)")
            continue
        if pred_name == "Background":
            stats["не_мусор"] += 1
            lines.append(f"{head} → не отправлено (не мусор)")
            continue

        before = len(bridge.ser.log)
        ok, msg = bridge.sort(pred_name)
        seq = ", ".join(f"{c}→{r}" for c, r in bridge.ser.log[before:])
        stats["отправлено"] += 1
        if pred_name == true_name:
            stats["верный_контейнер"] += 1
        else:
            stats["ошибочный_контейнер"] += 1
        status = "OK" if ok else f"ОШИБКА: {msg}"
        lines.append(f"{head} → {seq} [{status}]")

    summary = [
        "",
        "ИТОГО",
        f"Всего фото в тесте: {stats['всего']}",
        f"Не отправлено, модель не уверена: {stats['не_уверен']}",
        f"Не отправлено, не мусор: {stats['не_мусор']}",
        f"Отправлено в контейнер: {stats['отправлено']}",
        f"  из них в верный контейнер: {stats['верный_контейнер']}",
        f"  из них в ошибочный контейнер: {stats['ошибочный_контейнер']}",
    ]
    text = "\n".join(lines + summary) + "\n"
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    print(text)
    print(f"Сохранено: {OUT}")


if __name__ == "__main__":
    main()
