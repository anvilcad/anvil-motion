// SG90 on D9: 0, 90, 180 degrees, 600 ms each, then back to 90 and hold.
#include <Servo.h>
Servo s;
void setup() { s.attach(9); }
void loop() {
  int a[] = {0, 90, 180, 90};
  for (int i = 0; i < 4; i++) { s.write(a[i]); delay(600); }
  while (1) {}
}
