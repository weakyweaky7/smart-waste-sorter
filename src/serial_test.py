"""
Проверка связи с Arduino без камеры и модели.
  python src/serial_test.py          # интерактивно: вводишь P / A / M / D / S
  python src/serial_test.py --auto   # прогон всех команд по очереди
"""
import argparse
import time

from arduino_bridge import DROP_TIMEOUT, SELECT_TIMEOUT, ArduinoBridge, find_ports

EXPECT = {"P": "READY", "A": "READY", "M": "READY", "S": "READY", "D": "DONE"}
NAMES = {"P": "пластик, влево", "A": "бумага, вправо", "M": "металл, прямо",
         "D": "сброс лентой", "S": "исходное положение"}


def send(bridge, cmd):
    expected = EXPECT.get(cmd, "ERR")
    timeout = DROP_TIMEOUT if cmd == "D" else SELECT_TIMEOUT
    t0 = time.time()
    ok, reply = bridge._ask(cmd, expected, timeout)
    mark = "✓" if ok else "✗"
    print(f"{mark} {cmd} ({NAMES.get(cmd, '?')}) → {reply or 'тишина'}  [{time.time() - t0:.1f} с]")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port")
    ap.add_argument("--auto", action="store_true")
    args = ap.parse_args()

    print("Найденные порты:", find_ports() or "нет")
    bridge = ArduinoBridge(args.port)
    print(f"Подключено: {bridge.port}\n")

    try:
        if args.auto:
            results = [send(bridge, c) for c in ["S", "P", "D", "A", "D", "M", "D", "X", "S"]]
            print(f"\nУспешно {sum(results)}/{len(results)} (X должна дать ERR — это тоже успех)")
            return
        print("Команды: P A M D S, q — выход")
        while True:
            cmd = input("> ").strip().upper()
            if cmd in ("Q", "EXIT"):
                break
            if cmd:
                send(bridge, cmd[0])
    finally:
        bridge.close()


if __name__ == "__main__":
    main()
