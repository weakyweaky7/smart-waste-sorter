/*
  Trash Sorter: прошивка ESP32.

  Механика (лента едет от камеры к концу):
    камера --(SL шагов)--> левый шлагбаум --(SR шагов)--> правый шлагбаум --(SE шагов)--> конец

    Серво ведут себя как приводы непрерывного вращения: 1000/2000 мкс задают
    направление, 1500 мкс останавливает. По тесту 333 мс дают около 90°.
    После толчка или прохода серво возвращается обратным импульсом той же длительности.

  Связь: Wi-Fi (TCP-порт 3333, имя в сети trash-sorter.local) или USB (9600 бод).
  Команды одинаковые, ответ всегда одна строка в тот же канал, откуда пришла команда.
    P / A / M     -> выбрать класс: пластик / бумага / металл         -> READY
    D             -> провести предмет через ленту и шлагбаумы        -> DONE
    S             -> стоп мотора, оба шлагбаума домой (и проверка связи) -> READY
    F<n> / B<n>   -> калибровка: лента вперёд / назад на n шагов      -> READY
    L<angle> / R<angle> -> импульс около 90° в направлении профиля -> READY
    C<key> <val>  -> записать настройку в память ESP32                -> READY
    G             -> прочитать настройки -> CFG sl=.. sr=.. se=.. lh=.. lp=.. ls=.. rh=.. rp=.. rs=..
    I             -> адрес в сети -> IP 192.168.x.x  (или IP none, если Wi-Fi не подключён)
    другое        -> ERR
  Ключи настроек: sl sr se (шаги), lh lp ls rh rp rs (профили 60..120; 90 — дом),
  pld/prd (пауза после прохода левого/правого шлагбаума).
  Каждый активный импульс длится 333 мс, затем серво получает стоп-сигнал.
  После включения плата пишет READY.

  Питание: серво нельзя питать от 3V3 или GPIO ESP32. Для серво нужен отдельный
  стабилизированный источник 5 В с общим GND с ESP32. Эта прошивка не может
  защитить плату от короткого замыкания или неверного подключения питания.

  Проверка руками: Arduino IDE -> Serial Monitor, 9600 бод, вводить P, D, F200, L90, G, I ...
  При включении в Serial Monitor видно, подключилась ли плата к Wi-Fi и какой у неё IP.
*/

#include <ESP32Servo.h>
#include <Preferences.h>
#include <WiFi.h>
#include <ESPmDNS.h>

// ===================== WI-FI: раздача с телефона =====================
// Имя и пароль точки доступа телефона лежат в secrets.h (на GitHub не попадает).
// Скопируйте secrets.example.h в secrets.h и впишите свои. Сеть должна быть 2.4 ГГц
// (ESP32 не видит 5 ГГц): на iPhone включить «Максимальная совместимость».
#include "secrets.h"
const char *WIFI_SSID = SECRET_WIFI_SSID;
const char *WIFI_PASS = SECRET_WIFI_PASS;
const char *HOSTNAME  = "trash-sorter";  // в сети: trash-sorter.local
const int   TCP_PORT  = 3333;

// Запасной вариант: если раздача не найдена за 15 с, ESP32 сама раздаёт сеть.
// Подключите ноутбук к этой сети, адрес платы будет 192.168.4.1.
const char *AP_SSID   = "TrashSorter";
const char *AP_PASS   = "YOUR_AP_PASSWORD";  // не короче 8 символов
// =====================================================================

// ===================== ПИНЫ: сверить с проводкой =====================
// Пины по схеме подключения стенда: серво 13 и 14, драйвер STEP 15, DIR 16.
const int LEFT_SERVO_PIN  = 13;  // жёлтый провод левого серво
const int RIGHT_SERVO_PIN = 14;  // жёлтый провод правого серво
const int STEP_PIN        = 15;  // STEP на драйвере шагового мотора
const int DIR_PIN         = 16;  // DIR на драйвере
const int EN_PIN          = -1;  // EN на драйвере (-1, если не подключён)

// Серво с непрерывным вращением: длительность импульса задаёт время вращения,
// а не точный угол. Профиль выше/ниже домашнего значения выбирает направление.
const int SERVO_ANGLE_MIN = 60;
const int SERVO_ANGLE_MAX = 120;
const int SERVO_HOME_ANGLE = 90;
const int OLD_SERVO_PROFILE_RANGE = 360;  // только для переноса старых настроек
const int SERVO_STOP_US = 1500;
const int SERVO_CW_FAST_US = 2000;
const int SERVO_CCW_FAST_US = 1000;
const int GPIO13_CW_US = SERVO_CCW_FAST_US;
const int GPIO13_CCW_US = SERVO_CW_FAST_US;
const int GPIO14_CW_US = SERVO_CW_FAST_US;
const int GPIO14_CCW_US = SERVO_CCW_FAST_US;
const unsigned long SERVO_ROTATE_90_MS = 333;
const unsigned long SERVO_STOP_SETTLE_MS = 500;

// Лента
const int  BELT_SPEED_STEPS_PER_SEC = 310;  // рабочая скорость, примерно в 4 раза ниже исходной
const int  START_SPEED_STEPS_PER_SEC = 125; // скорость в начале и конце разгона
const int  RAMP_STEPS     = 300;   // за сколько шагов разгоняться
const bool DIR_FORWARD    = HIGH;  // если лента едет назад, поменяйте на LOW
// =====================================================================


// Настройки по умолчанию. Реальные значения хранятся в памяти ESP32 и меняются с сайта.
struct Config {
  long sl = 100;   // шаги: камера -> левый шлагбаум
  long sr = 150;   // шаги: левый -> правый шлагбаум
  long se = 150;   // шаги: правый шлагбаум -> конец ленты
  long lh = 90, lp = 100, ls = 89;  // левый: исходное положение, толчок, пропуск
  long rh = 90, rp = 80, rs = 92;  // правый: исходное положение, толчок, пропуск
  long pld = 1000; // пауза прохода левого шлагбаума
  long prd = 1000; // пауза прохода правого шлагбаума
} cfg;

Preferences prefs;
Servo leftGate, rightGate;
int leftLastPulseUs = SERVO_STOP_US;
int rightLastPulseUs = SERVO_STOP_US;
char selected = 0;  // 'P', 'A', 'M' или 0

// ---------- Настройки ----------

long *cfgField(const String &key) {
  if (key == "sl") return &cfg.sl;
  if (key == "sr") return &cfg.sr;
  if (key == "se") return &cfg.se;
  if (key == "lh") return &cfg.lh;
  if (key == "lp") return &cfg.lp;
  if (key == "ls") return &cfg.ls;
  if (key == "rh") return &cfg.rh;
  if (key == "rp") return &cfg.rp;
  if (key == "rs") return &cfg.rs;
  if (key == "pld") return &cfg.pld;
  if (key == "prd") return &cfg.prd;
  return nullptr;
}

const char *CFG_KEYS[] = {"sl", "sr", "se", "lh", "lp", "ls", "rh", "rp", "rs", "pld", "prd"};
const char *SERVO_CFG_KEYS[] = {"lh", "lp", "ls", "rh", "rp", "rs"};

void loadConfig() {
  // Один раз обновляем маршрут на новые расстояния и исправляем сохранённый
  // профиль толчка для обновлённого маршрута.
  // Остальные настройки серво сохраняются.
  prefs.begin("sorterv2", false);
  if (!prefs.getBool("routev1", false)) {
    prefs.putLong("sl", 100);
    prefs.putLong("sr", 150);
    prefs.putLong("se", 150);
    if (prefs.getLong("lp", cfg.lp) == OLD_SERVO_PROFILE_RANGE / 2) {
      prefs.putLong("lp", cfg.lp);
    }
    if (prefs.getLong("rp", cfg.rp) == OLD_SERVO_PROFILE_RANGE / 2) {
      prefs.putLong("rp", cfg.rp);
    }
    prefs.putBool("routev1", true);
  }
  // Разворачиваем направление толчка пластика на левом серво. Однократная
  // миграция нужна, потому что старое значение lp=60 уже сохранено в NVS.
  if (!prefs.getBool("lpdirv1", false)) {
    prefs.putLong("lp", 300);
    prefs.putBool("lpdirv1", true);
  }
  // Направление левого пропуска разворачиваем один раз: старый профиль 300
  // должен стать 60, сохраняя ту же скорость, но вращаясь в другую сторону.
  if (!prefs.getBool("lsdirv1", false)) {
    long oldPass = prefs.getLong("ls", OLD_SERVO_PROFILE_RANGE - cfg.ls);
    prefs.putLong("ls", OLD_SERVO_PROFILE_RANGE - constrain(oldPass, 0L, (long)OLD_SERVO_PROFILE_RANGE));
    prefs.putBool("lsdirv1", true);
  }
  // Разделяем старую общую паузу пропуска на левую и правую заслонки.
  // Ставим минимум 1 секунду, чтобы предмет успевал очистить каждый проход.
  if (!prefs.getBool("passdelv1", false)) {
    long oldDelay = prefs.getLong("pd", 1000L);
    long passDelay = max(1000L, oldDelay);
    prefs.putLong("pld", passDelay);
    prefs.putLong("prd", passDelay);
    prefs.putBool("passdelv1", true);
  }
  // Однократно переводим старые профили направлений в новый диапазон профилей.
  if (!prefs.getBool("sg90anglev1", false)) {
    long oldLp = prefs.getLong("lp", 300L);
    long oldLs = prefs.getLong("ls", 150L);
    long oldRp = prefs.getLong("rp", 60L);
    long oldRs = prefs.getLong("rs", 240L);
    prefs.putLong("lh", SERVO_HOME_ANGLE);
    prefs.putLong("rh", SERVO_HOME_ANGLE);
    prefs.putLong("lp", oldLp >= 180 ? 180 : 0);
    prefs.putLong("ls", oldLs >= 180 ? 180 : 0);
    prefs.putLong("rp", oldRp >= 180 ? 180 : 0);
    prefs.putLong("rs", oldRs >= 180 ? 180 : 0);
    prefs.putBool("sg90anglev1", true);
  }
  // Уменьшаем ход пропуска, сохраняя прежний рабочий ход толчка.
  if (!prefs.getBool("gate90v1", false)) {
    prefs.putLong("lh", 90);
    prefs.putLong("lp", 100);
    prefs.putLong("ls", 89);
    prefs.putLong("rh", 90);
    prefs.putLong("rp", 80);
    prefs.putLong("rs", 92);
    prefs.putBool("gate90v1", true);
  }
  for (const char *k : CFG_KEYS) {
    long *f = cfgField(k);
    *f = prefs.getLong(k, *f);
  }
  // Профили ограничиваем диапазоном 60..120; значение относительно home
  // выбирает направление, но не задаёт фактический угол серво.
  for (const char *k : SERVO_CFG_KEYS) {
    long *f = cfgField(k);
    *f = constrain(*f, (long)SERVO_ANGLE_MIN, (long)SERVO_ANGLE_MAX);
    prefs.putLong(k, *f);
  }
  prefs.end();
}

void saveField(const String &key, long value) {
  prefs.begin("sorterv2", false);
  prefs.putLong(key.c_str(), value);
  prefs.end();
}

void printConfig(Print &io) {
  io.print("CFG");
  for (const char *k : CFG_KEYS) {
    io.print(' ');
    io.print(k);
    io.print('=');
    io.print(*cfgField(k));
  }
  io.println();
}

// ---------- Механика ----------

void motorEnable(bool on) {
  if (EN_PIN >= 0) digitalWrite(EN_PIN, on ? LOW : HIGH);  // у A4988 EN активен по LOW
}

int &lastServoPulse(int pin) {
  return pin == LEFT_SERVO_PIN ? leftLastPulseUs : rightLastPulseUs;
}

void attachGateIfNeeded(Servo &s, int pin) {
  if (!s.attached()) {
    s.setPeriodHertz(50);
    s.attach(pin, SERVO_CCW_FAST_US, SERVO_CW_FAST_US);
  }
}

void applyServoPulse(Servo &s, int pin, int pulseUs) {
  attachGateIfNeeded(s, pin);
  s.writeMicroseconds(pulseUs);
  delay(SERVO_ROTATE_90_MS);
  s.writeMicroseconds(SERVO_STOP_US);
  delay(SERVO_STOP_SETTLE_MS);
  lastServoPulse(pin) = pulseUs;
}

void returnGate(Servo &s, int pin) {
  attachGateIfNeeded(s, pin);
  const int lastPulseUs = lastServoPulse(pin);
  if (lastPulseUs == SERVO_STOP_US) {
    s.writeMicroseconds(SERVO_STOP_US);
    delay(SERVO_STOP_SETTLE_MS);
    return;
  }

  const int reversePulseUs = lastPulseUs == SERVO_CW_FAST_US
                                 ? SERVO_CCW_FAST_US
                                 : SERVO_CW_FAST_US;
  applyServoPulse(s, pin, reversePulseUs);
  lastServoPulse(pin) = SERVO_STOP_US;
}

void moveGateTo(Servo &s, int pin, long profileAngle) {
  profileAngle = constrain(profileAngle, SERVO_ANGLE_MIN, SERVO_ANGLE_MAX);
  const long homeAngle = pin == LEFT_SERVO_PIN ? cfg.lh : cfg.rh;
  if (profileAngle == homeAngle) {
    returnGate(s, pin);
    return;
  }

  // Сначала возвращаем привод, если предыдущий импульс ещё не был отменён.
  // Так новый поворот всегда начинается из исходного положения.
  if (lastServoPulse(pin) != SERVO_STOP_US) returnGate(s, pin);

  const bool profileIncreases = profileAngle > homeAngle;
  const int pulseUs = pin == LEFT_SERVO_PIN
                          ? (profileIncreases ? GPIO13_CW_US : GPIO13_CCW_US)
                          : (profileIncreases ? GPIO14_CCW_US : GPIO14_CW_US);
  applyServoPulse(s, pin, pulseUs);
}

void setGate(Servo &s, int pin, long profileAngle) {
  moveGateTo(s, pin, profileAngle);
}

void runBelt(long steps, bool forward = true) {
  if (steps <= 0) return;
  motorEnable(true);
  digitalWrite(DIR_PIN, forward ? DIR_FORWARD : !DIR_FORWARD);
  delayMicroseconds(5);

  for (long i = 0; i < steps; i++) {
    long fromEdge = min(i, steps - 1 - i);  // разгон в начале, торможение в конце
    int speed = BELT_SPEED_STEPS_PER_SEC;
    if (fromEdge < RAMP_STEPS) {
      speed = START_SPEED_STEPS_PER_SEC +
              (long)(BELT_SPEED_STEPS_PER_SEC - START_SPEED_STEPS_PER_SEC) * fromEdge / RAMP_STEPS;
    }
    int periodUs = 1000000L / speed;  // период импульсов STEP из заданной скорости
    digitalWrite(STEP_PIN, HIGH);
    delayMicroseconds(5);
    digitalWrite(STEP_PIN, LOW);
    delayMicroseconds(max(1, periodUs - 5));
    if ((i & 1023) == 0) yield();  // не мешаем фоновым задачам ESP32
  }
  motorEnable(false);
}

// Коротко вращает серво для толчка, затем возвращает его обратным вращением.
void push(Servo &gate, int pin, long pushProfile) {
  setGate(gate, pin, pushProfile);
  returnGate(gate, pin);
}

// Полный путь предмета для выбранного класса
void sortItem() {
  // Перед сортировкой приводим оба шлагбаума в выбранное домашнее положение.
  moveGateTo(leftGate, LEFT_SERVO_PIN, cfg.lh);
  moveGateTo(rightGate, RIGHT_SERVO_PIN, cfg.rh);
  runBelt(cfg.sl);                         // 100 шагов: камера -> левый шлагбаум
  if (selected == 'P') {                   // пластик: остановить ленту, толкнуть левым серво
    push(leftGate, LEFT_SERVO_PIN, cfg.lp);
    return;
  }

  setGate(leftGate, LEFT_SERVO_PIN, cfg.ls); // бумага и металл: открыть левый проход
  runBelt(cfg.sr);                         // левый -> правый шлагбаум; предмет полностью проходит левый
  delay(cfg.pld);                          // отдельная пауза прохода левого шлагбаума
  returnGate(leftGate, LEFT_SERVO_PIN);    // закрыть левый после прохода предмета

  if (selected == 'A') {                   // бумага: правый толкает и возвращается
    push(rightGate, RIGHT_SERVO_PIN, cfg.rp);
    return;
  }

  setGate(rightGate, RIGHT_SERVO_PIN, cfg.rs); // металл: открыть правый проход
  runBelt(cfg.se);                         // ещё 150 шагов: правый шлагбаум -> конец
  delay(cfg.prd);                          // отдельная пауза прохода правого шлагбаума
  returnGate(rightGate, RIGHT_SERVO_PIN); // металл прошёл правый шлагбаум: вернуть правый
}

// ---------- Wi-Fi ----------

WiFiServer server(TCP_PORT);
WiFiClient client;

void startWifi() {
  WiFi.mode(WIFI_STA);
  WiFi.setHostname(HOSTNAME);
  WiFi.setAutoReconnect(true);
  WiFi.begin(WIFI_SSID, WIFI_PASS);

  Serial.print("WIFI connecting to ");
  Serial.println(WIFI_SSID);
  unsigned long t0 = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - t0 < 15000) delay(250);


  if (WiFi.status() == WL_CONNECTED) {
    Serial.print("WIFI OK, IP ");
    Serial.println(WiFi.localIP());
  } else {
    Serial.println("WIFI FAIL: раздача не найдена, включаю свою сеть");
    WiFi.disconnect(true);
    WiFi.mode(WIFI_AP);
    WiFi.softAP(AP_SSID, AP_PASS);
    Serial.print("WIFI AP ");
    Serial.print(AP_SSID);
    Serial.print(", пароль ");
    Serial.print(AP_PASS);
    Serial.print(", IP ");
    Serial.println(WiFi.softAPIP());
  }
  MDNS.begin(HOSTNAME);
  MDNS.addService("sorter", "tcp", TCP_PORT);
  server.begin();
  server.setNoDelay(true);
}

// Новый клиент заменяет старого: удобно, когда сайт перезапускается
void acceptClient() {
  WiFiClient incoming = server.accept();
  if (!incoming) return;
  if (client) client.stop();
  client = incoming;
  client.setNoDelay(true);
  client.println("READY");
}

// ---------- Протокол ----------

// Остаток строки после буквы команды: "200", "sl 1500" и т.п.
String readArg(Stream &io) {
  String s;
  unsigned long t0 = millis();
  while (millis() - t0 < 300) {
    if (!io.available()) { delay(1); continue; }
    char ch = io.read();
    if (ch == '\n' || ch == '\r') break;
    s += ch;
  }
  s.trim();
  return s;
}

void reply(Print &io, const char *msg) { io.println(msg); }

void handle(Stream &io) {
  if (!io.available()) return;

  char c = io.read();
  if (c == '\n' || c == '\r' || c == ' ') return;  // переводы строк от Serial Monitor
  if (c >= 'a' && c <= 'z') c = c - 'a' + 'A';

  switch (c) {
    case 'P': case 'A': case 'M':
      selected = c;
      reply(io, "READY");
      break;

    case 'D':
      if (!selected) { reply(io, "ERR"); break; }
      sortItem();
      selected = 0;
      reply(io, "DONE");
      break;

    case 'S':
      motorEnable(false);
      selected = 0;
      returnGate(leftGate, LEFT_SERVO_PIN);
      returnGate(rightGate, RIGHT_SERVO_PIN);
      reply(io, "READY");
      break;

    case 'F': case 'B': {
      long n = readArg(io).toInt();
      if (n <= 0 || n > 200000) { reply(io, "ERR"); break; }
      runBelt(n, c == 'F');
      reply(io, "READY");
      break;
    }

    case 'L': case 'R': {
      String arg = readArg(io);
      int sp = arg.indexOf(' ');
      long angle = (sp < 0 ? arg : arg.substring(0, sp)).toInt();
      if (arg.length() == 0 || angle < SERVO_ANGLE_MIN || angle > SERVO_ANGLE_MAX) { reply(io, "ERR"); break; }
      moveGateTo(c == 'L' ? leftGate : rightGate,
                 c == 'L' ? LEFT_SERVO_PIN : RIGHT_SERVO_PIN, angle);
      reply(io, "READY");
      break;
    }

    case 'C': {
      String arg = readArg(io);           // "sl 1500"
      int sp = arg.indexOf(' ');
      if (sp < 0) { reply(io, "ERR"); break; }
      String key = arg.substring(0, sp);
      key.toLowerCase();
      long value = arg.substring(sp + 1).toInt();
      long *f = cfgField(key);
      if (!f || value < 0) { reply(io, "ERR"); break; }
      if (key == "lh" || key == "lp" || key == "ls" ||
          key == "rh" || key == "rp" || key == "rs") {
        if (value < SERVO_ANGLE_MIN || value > SERVO_ANGLE_MAX) { reply(io, "ERR"); break; }
      }
      *f = value;
      saveField(key, value);
      reply(io, "READY");
      break;
    }

    case 'G':
      printConfig(io);
      break;

    case 'I':
      if (WiFi.status() == WL_CONNECTED) {
        io.print("IP ");
        io.println(WiFi.localIP());
      } else if (WiFi.getMode() == WIFI_AP) {
        io.print("IP ");
        io.print(WiFi.softAPIP());
        io.println(" (своя сеть TrashSorter)");
      } else {
        reply(io, "IP none");
      }
      break;

    default:
      reply(io, "ERR");
      break;
  }
}

void setup() {
  Serial.begin(9600);

  pinMode(STEP_PIN, OUTPUT);
  pinMode(DIR_PIN, OUTPUT);
  digitalWrite(STEP_PIN, LOW);
  if (EN_PIN >= 0) pinMode(EN_PIN, OUTPUT);
  motorEnable(false);

  loadConfig();
  ESP32PWM::allocateTimer(0);
  ESP32PWM::allocateTimer(1);
  // На старте серво не подключаем и не двигаем: команда движения приходит
  // только при явной калибровке или сортировке.

  startWifi();
  reply(Serial, "READY");
}

void loop() {
  acceptClient();
  handle(Serial);
  if (client && client.connected()) handle(client);
}
