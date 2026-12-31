// Fixed-vector replay only. Requires an Arduino-compatible TFLite Micro port.
#include <Arduino.h>
#include <tensorflow/lite/micro/all_ops_resolver.h>
#include <tensorflow/lite/micro/micro_interpreter.h>
#include <tensorflow/lite/schema/schema_generated.h>
#include "model_data.h"
alignas(16) static uint8_t arena[64*1024];
void setup() {
  Serial.begin(115200);
  delay(2000);
  const tflite::Model* model=tflite::GetModel(model_data);
  static tflite::AllOpsResolver ops;
  static tflite::MicroInterpreter net(model,ops,arena,sizeof arena);
  if(net.AllocateTensors()!=kTfLiteOk){Serial.println("allocation failed");return;}
  auto x=net.input(0), y=net.output(0);
  if(x->type!=kTfLiteInt8 || y->type!=kTfLiteInt8 ||
     x->bytes*5!=sizeof inputs || y->bytes!=5){Serial.println("shape mismatch");return;}
  Serial.println("trial,invoke_us,max_abs_error_lsb");
  for(int i=0;i<5;i++){
    memcpy(x->data.int8,inputs+i*x->bytes,x->bytes);
    if(net.Invoke()!=kTfLiteOk)return;
    unsigned long start=micros();
    for(int j=0;j<100;j++) if(net.Invoke()!=kTfLiteOk)return;
    unsigned long elapsed=micros()-start;
    int err=0;
    for(int j=0;j<5;j++){
      int delta=abs(int(y->data.int8[j])-int(expected[i*5+j]));
      if(delta>err)err=delta;
    }
    Serial.print(i); Serial.print(","); Serial.print(elapsed/100.0);
    Serial.print(","); Serial.println(err);
  }
}
void loop(){}
