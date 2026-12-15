/*
  Trash Sorter: прошивка Arduino Uno.

  Механика:
    - левый серво: в покое качалка горизонтальна (поперёк ленты, 127°);
        пластик -> качалка встаёт вертикально (34°), предмет уходит влево;
        металл  -> качалка уходит в другую сторону до упора (180°), предмет едет прямо;
    - правый серво (бумага) пока не используется, бумага едет как есть;
    - шаговый мотор (через драйвер A4988 / DRV8825) крутит ленту и сбрасывает предмет;
    - после сброса (D) левый серво сам возвращается в покой.

  Протокол (USB, 9600 бод, команда = одна буква, ответ = строка с '\n'):
    P  -> левый серво на ANGLE_PLASTIC (пластик)   -> READY
    A  -> бумага: пока серво не двигается            -> READY
    M  -> левый серво на ANGLE_METAL (металл)      -> READY
    D  -> лента едет, предмет падает, серво в покой -> DONE
    S  -> сброс: серво в покой, мотор стоп -> READY  (используется и как проверка связи)
    L<угол> -> калибровка: левый серво (пин SERVO_PIN) на угол 0..180, например L45  -> READY
    R<угол> -> калибровка: правый серво (пин SERVO2_PIN) на угол 0..180, например R120 -> READY
    другое -> ERR
  После включения плата сама пишет READY.

  Проверка без ноутбука-программы: Arduino IDE -> Serial Monitor, 9600 бод,
  вводите P, A, M, D, S. Переводы строк игнорируются, их можно не отключать.
*/

#include <Servo.h>

// ===================== НАСТРОЙКИ: сверить с проводкой =====================
const int SERVO_PIN = 8;     // левый серво (пластик): жёлтый провод
const int SERVO2_PIN = 9;    // правый серво (бумага): жёлтый провод второго серво
const int STEP_PIN  = 3;     // STEP на драйвере шагового мотора
const int DIR_PIN   = 2;     // DIR на драйвере
const int EN_PIN    = -1;     // EN на драйвере (если не подключён, поставьте -1)

// Углы левого серво (0..180), найдены калибровкой на сайте.
const int ANGLE_HOME     = 127;  // покой: качалка горизонтальна
const int ANGLE_PLASTIC  = 34;   // пластик: качалка вертикальна, предмет уходит влево
const int ANGLE_METAL    = 180;  // металл: нужно было бы 214°, но SG90 физически не дальше 180°
const int SERVO_SETTLE_MS = 800; // сколько ждать, пока серво доедет (ход до 93°)

// Лента. Подбирается опытным путём: предмет должен уехать с ленты целиком.
const long DROP_STEPS        = 3200;  // сколько шагов ехать на команду D
const int  STEP_DELAY_US     = 800;   // пауза между шагами на полной скорости (меньше = быстрее)
const int  START_DELAY_US    = 2000;  // пауза на старте (плавный разгон, чтобы мотор не пропускал шаги)
const int  RAMP_STEPS        = 300;   // за сколько шагов разгоняться
const bool DIR_FORWARD       = HIGH;  // если лента едет назад, поменяйте на LOW
// ==========================================================================

Servo flap;    // левый серво: пластик / металл
Servo flap2;   // правый серво (бумага), пока только для калибровки

void motorEnable(bool on) {
  if (EN_PIN >= 0) digitalWrite(EN_PIN, on ? LOW : HIGH);  // у A4988 EN активен по LOW
}

void setFlap(int angle) {
  flap.write(angle);
  delay(SERVO_SETTLE_MS);
}

void runBelt(long steps) {
  motorEnable(true);
  digitalWrite(DIR_PIN, DIR_FORWARD);
  delayMicroseconds(5);

  for (long i = 0; i < steps; i++) {
    // Трапеция скорости: разгон в начале, торможение в конце
    long fromEdge = min(i, steps - 1 - i);
    int d = STEP_DELAY_US;
    if (fromEdge < RAMP_STEPS) {
      d = START_DELAY_US - (long)(START_DELAY_US - STEP_DELAY_US) * fromEdge / RAMP_STEPS;
    }
    digitalWrite(STEP_PIN, HIGH);
    delayMicroseconds(5);
    digitalWrite(STEP_PIN, LOW);
    delayMicroseconds(d);
  }

  motorEnable(false);  // мотор не греется, пока стоит
}

void reply(const char *msg) {
  Serial.println(msg);
}

void setup() {
  Serial.begin(9600);

  pinMode(STEP_PIN, OUTPUT);
  pinMode(DIR_PIN, OUTPUT);
  if (EN_PIN >= 0) pinMode(EN_PIN, OUTPUT);
  motorEnable(false);

  flap.attach(SERVO_PIN);
  flap2.attach(SERVO2_PIN);
  setFlap(ANGLE_HOME);
  Serial.setTimeout(100);  // сколько ждать цифры угла после L / R

  reply("READY");
}

void loop() {
  if (!Serial.available()) return;

  char c = Serial.read();
  if (c == '\n' || c == '\r' || c == ' ') return;  // мусор от Serial Monitor
  if (c >= 'a' && c <= 'z') c = c - 'a' + 'A';     // p, a, m, d, s тоже подходят

  switch (c) {
    case 'P': setFlap(ANGLE_PLASTIC);  reply("READY"); break;
    case 'A': setFlap(ANGLE_HOME);     reply("READY"); break;  // правый серво подключим позже
    case 'M': setFlap(ANGLE_METAL);    reply("READY"); break;
    case 'D': runBelt(DROP_STEPS); setFlap(ANGLE_HOME); reply("DONE"); break;
    case 'S': motorEnable(false); setFlap(ANGLE_HOME); reply("READY"); break;
    case 'L':
    case 'R': {
      // Калибровка: L45 / R120 — повернуть серво на заданный угол
      int angle = Serial.parseInt();
      if (angle < 0 || angle > 180) { reply("ERR"); break; }
      if (c == 'L') flap.write(angle); else flap2.write(angle);
      delay(SERVO_SETTLE_MS);
      reply("READY");
      break;
    }
    default:  reply("ERR"); break;
  }
}
