/*
  Trash Sorter: прошивка ESP32.

  Механика (лента едет от камеры к концу):
    камера --(SL шагов)--> левый шлагбаум --(SR шагов)--> правый шлагбаум --(SE шагов)--> конец

    Левый шлагбаум:  пластик -> толкает (LP, 34°), предмет падает влево;
                     металл / бумага -> открывается (LS, 214°), предмет едет дальше.
    Правый шлагбаум: бумага -> толкает (RP, 34°), предмет падает;
                     металл -> открывается (RS, 214°), предмет едет до конца ленты.
    После каждого действия шлагбаум возвращается в покой (LH / RH, 127°).

  Протокол (USB, 9600 бод). Ответ всегда одна строка.
    P / A / M     -> выбрать класс: пластик / бумага / металл         -> READY
    D             -> провести предмет через ленту и шлагбаумы        -> DONE
    S             -> всё в покой, мотор стоп (и проверка связи)       -> READY
    F<n> / B<n>   -> калибровка: лента вперёд / назад на n шагов      -> READY
    L<deg> / R<deg> -> калибровка: левый / правый серво на угол 0..360 -> READY
    C<key> <val>  -> записать настройку в память ESP32                -> READY
    G             -> прочитать настройки -> CFG sl=.. sr=.. se=.. lh=.. lp=.. ls=.. rh=.. rp=.. rs=..
    другое        -> ERR
  Ключи настроек: sl sr se (шаги), lh lp ls rh rp rs (углы), st (мс на поворот серво).
  После включения плата пишет READY.

  Проверка руками: Arduino IDE -> Serial Monitor, 9600 бод, вводить P, D, F200, L90, G ...
*/

#include <ESP32Servo.h>
#include <Preferences.h>

// ===================== ПИНЫ: сверить с проводкой =====================
// Выбраны пины, которые есть и на обычной ESP32, и на ESP32-S3, и не мешают загрузке.
const int LEFT_SERVO_PIN  = 13;  // жёлтый провод левого серво
const int RIGHT_SERVO_PIN = 14;  // жёлтый провод правого серво
const int STEP_PIN        = 18;  // STEP на драйвере шагового мотора
const int DIR_PIN         = 21;  // DIR на драйвере
const int EN_PIN          = -1;  // EN на драйвере (-1, если не подключён)

// Серво на 360°: угол 0..360 переводится в импульс SERVO_MIN_US..SERVO_MAX_US.
// Если серво не доходит до нужного угла или переходит его, подправьте эти два числа.
const int SERVO_RANGE_DEG = 360;
const int SERVO_MIN_US    = 500;
const int SERVO_MAX_US    = 2500;

// Лента
const int  STEP_DELAY_US  = 800;   // пауза между шагами на полной скорости (меньше = быстрее)
const int  START_DELAY_US = 2000;  // пауза на старте, плавный разгон
const int  RAMP_STEPS     = 300;   // за сколько шагов разгоняться
const bool DIR_FORWARD    = HIGH;  // если лента едет назад, поменяйте на LOW
const int  PUSH_HOLD_MS   = 500;   // сколько шлагбаум держит толчок перед возвратом
// =====================================================================

// Настройки по умолчанию. Реальные значения хранятся в памяти ESP32 и меняются с сайта.
struct Config {
  long sl = 2000;  // шаги: камера -> левый шлагбаум
  long sr = 2000;  // шаги: левый -> правый шлагбаум
  long se = 2000;  // шаги: правый шлагбаум -> конец ленты
  long lh = 127, lp = 34, ls = 214;  // левый: покой, толчок, пропуск
  long rh = 127, rp = 34, rs = 214;  // правый: покой, толчок, пропуск
  long st = 1000;  // мс на поворот серво
} cfg;

Preferences prefs;
Servo leftGate, rightGate;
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
  if (key == "st") return &cfg.st;
  return nullptr;
}

const char *CFG_KEYS[] = {"sl", "sr", "se", "lh", "lp", "ls", "rh", "rp", "rs", "st"};

void loadConfig() {
  prefs.begin("sorter", true);
  for (const char *k : CFG_KEYS) {
    long *f = cfgField(k);
    *f = prefs.getLong(k, *f);
  }
  prefs.end();
}

void saveField(const String &key, long value) {
  prefs.begin("sorter", false);
  prefs.putLong(key.c_str(), value);
  prefs.end();
}

void printConfig() {
  Serial.print("CFG");
  for (const char *k : CFG_KEYS) {
    Serial.print(' ');
    Serial.print(k);
    Serial.print('=');
    Serial.print(*cfgField(k));
  }
  Serial.println();
}

// ---------- Механика ----------

void motorEnable(bool on) {
  if (EN_PIN >= 0) digitalWrite(EN_PIN, on ? LOW : HIGH);  // у A4988 EN активен по LOW
}

void setGate(Servo &s, long deg) {
  deg = constrain(deg, 0, SERVO_RANGE_DEG);
  s.writeMicroseconds(map(deg, 0, SERVO_RANGE_DEG, SERVO_MIN_US, SERVO_MAX_US));
  delay(cfg.st);
}

void runBelt(long steps, bool forward = true) {
  if (steps <= 0) return;
  motorEnable(true);
  digitalWrite(DIR_PIN, forward ? DIR_FORWARD : !DIR_FORWARD);
  delayMicroseconds(5);

  for (long i = 0; i < steps; i++) {
    long fromEdge = min(i, steps - 1 - i);  // разгон в начале, торможение в конце
    int d = STEP_DELAY_US;
    if (fromEdge < RAMP_STEPS) {
      d = START_DELAY_US - (long)(START_DELAY_US - STEP_DELAY_US) * fromEdge / RAMP_STEPS;
    }
    digitalWrite(STEP_PIN, HIGH);
    delayMicroseconds(5);
    digitalWrite(STEP_PIN, LOW);
    delayMicroseconds(d);
    if ((i & 1023) == 0) yield();  // не мешаем фоновым задачам ESP32
  }
  motorEnable(false);
}

void homeAll() {
  leftGate.writeMicroseconds(map(cfg.lh, 0, SERVO_RANGE_DEG, SERVO_MIN_US, SERVO_MAX_US));
  rightGate.writeMicroseconds(map(cfg.rh, 0, SERVO_RANGE_DEG, SERVO_MIN_US, SERVO_MAX_US));
  delay(cfg.st);
}

// Шлагбаум сталкивает предмет и возвращается в покой
void push(Servo &gate, long pushDeg, long homeDeg) {
  setGate(gate, pushDeg);
  delay(PUSH_HOLD_MS);
  setGate(gate, homeDeg);
}

// Полный путь предмета для выбранного класса
void sortItem() {
  runBelt(cfg.sl);                         // доехать до левого шлагбаума
  if (selected == 'P') {                   // пластик: сталкиваем влево
    push(leftGate, cfg.lp, cfg.lh);
    return;
  }

  setGate(leftGate, cfg.ls);               // металл и бумага: пропускаем
  runBelt(cfg.sr);                         // доехать до правого шлагбаума
  setGate(leftGate, cfg.lh);

  if (selected == 'A') {                   // бумага: сталкиваем правым
    push(rightGate, cfg.rp, cfg.rh);
    return;
  }

  setGate(rightGate, cfg.rs);              // металл: пропускаем до конца ленты
  runBelt(cfg.se);
  setGate(rightGate, cfg.rh);
}

// ---------- Протокол ----------

void reply(const char *msg) { Serial.println(msg); }

void setup() {
  Serial.begin(9600);
  Serial.setTimeout(100);  // сколько ждать числа после F / B / L / R / C

  pinMode(STEP_PIN, OUTPUT);
  pinMode(DIR_PIN, OUTPUT);
  if (EN_PIN >= 0) pinMode(EN_PIN, OUTPUT);
  motorEnable(false);

  loadConfig();
  ESP32PWM::allocateTimer(0);
  ESP32PWM::allocateTimer(1);
  leftGate.setPeriodHertz(50);
  rightGate.setPeriodHertz(50);
  leftGate.attach(LEFT_SERVO_PIN, SERVO_MIN_US, SERVO_MAX_US);
  rightGate.attach(RIGHT_SERVO_PIN, SERVO_MIN_US, SERVO_MAX_US);
  homeAll();

  reply("READY");
}

void loop() {
  if (!Serial.available()) return;

  char c = Serial.read();
  if (c == '\n' || c == '\r' || c == ' ') return;  // переводы строк от Serial Monitor
  if (c >= 'a' && c <= 'z') c = c - 'a' + 'A';

  switch (c) {
    case 'P': case 'A': case 'M':
      selected = c;
      reply("READY");
      break;

    case 'D':
      if (!selected) { reply("ERR"); break; }
      sortItem();
      selected = 0;
      reply("DONE");
      break;

    case 'S':
      motorEnable(false);
      selected = 0;
      homeAll();
      reply("READY");
      break;

    case 'F': case 'B': {
      long n = Serial.parseInt();
      if (n <= 0 || n > 200000) { reply("ERR"); break; }
      runBelt(n, c == 'F');
      reply("READY");
      break;
    }

    case 'L': case 'R': {
      long deg = Serial.parseInt();
      if (deg < 0 || deg > SERVO_RANGE_DEG) { reply("ERR"); break; }
      setGate(c == 'L' ? leftGate : rightGate, deg);
      reply("READY");
      break;
    }

    case 'C': {
      String key = Serial.readStringUntil(' ');
      key.trim();
      key.toLowerCase();
      long value = Serial.parseInt();
      long *f = cfgField(key);
      if (!f || value < 0) { reply("ERR"); break; }
      *f = value;
      saveField(key, value);
      reply("READY");
      break;
    }

    case 'G':
      printConfig();
      break;

    default:
      reply("ERR");
      break;
  }
}
