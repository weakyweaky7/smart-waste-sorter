"""Python ↔ ESP32 bridge over TCP (Wi-Fi) or USB serial.

Set SORTER_HOST to use the Wi-Fi firmware, for example ``trash-sorter.local``
or ``192.168.4.1``. With no host configured, the bridge retains USB discovery.
"""
import glob
import os
import socket
import threading
import time

import serial

CMD = {"Plastic": "P", "Paper": "A", "Metal": "M"}

BAUD = 9600
DEFAULT_TCP_PORT = 3333
# S homes both gates; allow for the configured servo return delay on each gate.
SELECT_TIMEOUT = 8
DROP_TIMEOUT = 120
SERVO_MIN_ANGLE = 60
SERVO_MAX_ANGLE = 120


def find_ports():
    """Find a USB serial port, or use SORTER_PORT if explicitly configured."""
    if os.environ.get("SORTER_PORT"):
        return [os.environ["SORTER_PORT"]]

    from serial.tools import list_ports
    found = []
    for p in list_ports.comports():
        name = p.device
        desc = f"{p.description} {p.manufacturer or ''}".lower()
        if "bluetooth" in name.lower() or "debug-console" in name:
            continue
        if p.vid is not None or any(k in desc for k in ("ch340", "cp210", "usb", "uart", "arduino")):
            found.append(name)
    if not found:
        patterns = ["/dev/cu.usbserial*", "/dev/cu.wchusbserial*", "/dev/cu.SLAB_USBtoUART*",
                    "/dev/cu.usbmodem*"]
        found = [p for pat in patterns for p in glob.glob(pat)]
    return sorted(found)


class ArduinoBridge:
    """Implements the same command protocol over TCP or USB serial."""

    def __init__(self, port=None, baud=BAUD, host=None, tcp_port=None):
        self._lock = threading.RLock()
        self._tcp = host or os.environ.get("SORTER_HOST")
        self._tcp_port = int(tcp_port or os.environ.get("SORTER_TCP_PORT", DEFAULT_TCP_PORT))
        self.ser = None
        self.sock = None
        self._rx_buffer = bytearray()

        if self._tcp:
            try:
                self.sock = socket.create_connection((self._tcp, self._tcp_port), timeout=5)
                self.sock.settimeout(5)
                self.port = f"Wi-Fi {self._tcp}:{self._tcp_port}"
                # The ESP32 sends READY when a TCP client connects.
                greeting = self._readline(5)
                if greeting != "READY":
                    raise RuntimeError(f"ESP32 не прислала READY при подключении: {greeting or 'тишина'}")
            except Exception:
                self.close()
                raise
            return

        if port is None:
            ports = find_ports()
            if not ports:
                raise RuntimeError(
                    "Не задан SORTER_HOST для Wi-Fi и не найдена ESP32 по USB. "
                    "Для Wi-Fi укажи IP/имя платы в SORTER_HOST."
                )
            port = ports[0]
        self.port = port
        self.ser = serial.Serial()
        self.ser.port, self.ser.baudrate, self.ser.timeout = port, baud, 1
        self.ser.dtr = False
        self.ser.rts = False
        self.ser.open()
        try:
            self.ser.rts = True
            time.sleep(0.1)
            self.ser.rts = False
        except OSError:
            pass
        self._wait_boot()

    def _readline(self, timeout):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            newline = self._rx_buffer.find(b"\n")
            if newline >= 0:
                line = bytes(self._rx_buffer[:newline])
                del self._rx_buffer[:newline + 1]
                return line.decode(errors="ignore").strip()
            try:
                self.sock.settimeout(max(0.01, deadline - time.monotonic()))
                chunk = self.sock.recv(256)
                if not chunk:
                    return ""
                self._rx_buffer.extend(chunk)
            except socket.timeout:
                return ""
        return ""

    def _wait_boot(self, timeout=6):
        end = time.time() + timeout
        while time.time() < end:
            if self.ser.readline().decode(errors="ignore").strip() == "READY":
                break
        self.ser.reset_input_buffer()

    def _ask(self, cmd, expected, timeout):
        with self._lock:
            try:
                if self._tcp:
                    self.sock.settimeout(timeout)
                    self.sock.sendall(cmd.encode())
                    reply = self._readline(timeout)
                else:
                    self.ser.reset_input_buffer()
                    self.ser.write(cmd.encode())
                    self.ser.flush()
                    end = time.time() + timeout
                    reply = ""
                    while time.time() < end:
                        line = self.ser.readline().decode(errors="ignore").strip()
                        if line:
                            reply = line
                            break
            except (OSError, serial.SerialException) as exc:
                return False, str(exc)
            return reply == expected, reply

    def ping(self):
        return self._ask("S\n", "READY", SELECT_TIMEOUT)

    def move(self, servo, angle):
        if servo not in ("L", "R"):
            return False, "Серво должно быть L или R"
        angle = max(SERVO_MIN_ANGLE, min(SERVO_MAX_ANGLE, int(angle)))
        command = f"{servo}{angle}"
        return self._ask(f"{command}\n", "READY", SELECT_TIMEOUT)

    def belt(self, steps):
        steps = int(steps)
        if steps == 0:
            return True, "READY"
        cmd = "F" if steps > 0 else "B"
        timeout = 5 + abs(steps) * 0.003
        return self._ask(f"{cmd}{abs(steps)}\n", "READY", timeout)

    def get_config(self):
        ok, reply = self._ask("G\n", "", SELECT_TIMEOUT)
        if not reply.startswith("CFG"):
            return None
        try:
            return {k: int(v) for k, v in (kv.split("=", 1) for kv in reply.split()[1:])}
        except (TypeError, ValueError):
            return None

    def set_config(self, key, value):
        return self._ask(f"C{key} {int(value)}\n", "READY", SELECT_TIMEOUT)

    def sort(self, label):
        if label not in CMD:
            return False, "Класс не для контейнера, ничего не отправлено"
        # Keep selection + DROP atomic: no other caller may interleave commands.
        with self._lock:
            ok, reply = self._ask(f"{CMD[label]}\n", "READY", SELECT_TIMEOUT)
            if not ok:
                return False, f"ожидали READY, получили: {reply or 'тишина'}"
            ok, reply = self._ask("D\n", "DONE", DROP_TIMEOUT)
            if not ok:
                return False, f"ожидали DONE, получили: {reply or 'тишина'}"
        return True, "DONE"

    def close(self):
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None
        if self.ser is not None:
            try:
                self.ser.close()
            except (OSError, serial.SerialException):
                pass
            self.ser = None
