// Joystick x (A0) steers the servo on D9; pressing the stick (D2, active low) centres it.
#include <Servo.h>
Servo s;
int last = -1;
void setup() { s.attach(9); pinMode(2, INPUT_PULLUP); Serial.begin(115200); }
void loop() {
  int target = digitalRead(2) == LOW ? 90 : map(analogRead(A0), 0, 1023, 0, 180);
  if (abs(target - last) >= 3) { Serial.print("target "); Serial.println(target); last = target; }
  s.write(target);
  delay(5);
}
