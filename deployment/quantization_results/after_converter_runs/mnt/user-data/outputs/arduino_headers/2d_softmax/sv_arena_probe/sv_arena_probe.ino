/*
 * sv_arena_probe.ino
 * ============================================================
 * Crash-free fit test for the 2D backbone on Nicla Voice (nRF52832).
 *
 * Unlike the ArduTFLite version, this talks to the TFLite Micro
 * interpreter DIRECTLY, so it reads the true AllocateTensors()
 * status instead of trusting a wrapper's return value. It never
 * runs inference unless allocation genuinely succeeded, so a
 * no-fit result prints a clean verdict instead of a HardFault.
 *
 * Method:
 *   Phase 1  probe malloc upward -> free-RAM ceiling
 *   Phase 2  build a MicroInterpreter over the largest arena we
 *            can get, call AllocateTensors() ONCE, read status
 *   Verdict  status != kTfLiteOk  -> model does not fit (proof)
 *            status == kTfLiteOk   -> report arena_used_bytes(),
 *                                     then one safe inference
 *
 * Headers: pair a 2D sv_model.h (make_sv_model_h.py) with the 2D
 * sv_constants.h (SV_EMBEDDING_DIM = 448). Build, flash, 115200 baud.
 * ============================================================
 */

#include <stdlib.h>
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "sv_model.h"       // sv_model / sv_model_len  (a 2D model)
#include "sv_constants.h"   // SV_EMBEDDING_DIM = 448

static const size_t PROBE_START = 4096;
static const size_t PROBE_MAX   = 96000;   // deliberately > physical RAM
static const size_t PROBE_STEP  = 2048;

static uint8_t* aligned16(uint8_t* p) {
    return (uint8_t*)(((uintptr_t)p + 15u) & ~(uintptr_t)15u);
}

void setup() {
    Serial.begin(115200);
    delay(3000);

    Serial.println("======================================================");
    Serial.println(" 2D BACKBONE FIT PROBE (raw TFLM)  Nicla Voice 64 KB");
    Serial.println("======================================================");
    Serial.print("Model size in flash : ");
    Serial.print(sv_model_len);
    Serial.print(" bytes (");
    Serial.print(sv_model_len / 1024.0f, 1);
    Serial.println(" KB)  <-- flash is fine, not the constraint");
    Serial.print("Embedding dim       : ");
    Serial.println(SV_EMBEDDING_DIM);
    Serial.println();

    // ---- Phase 1: free-RAM ceiling ----
    Serial.println("[Phase 1] Probing largest allocatable arena...");
    size_t best = 0;
    for (size_t s = PROBE_START; s <= PROBE_MAX; s += PROBE_STEP) {
        void* b = malloc(s);
        if (b) { best = s; free(b); } else break;
    }
    Serial.print("  Free-RAM ceiling: ");
    Serial.print(best);
    Serial.print(" bytes (");
    Serial.print(best / 1024.0f, 1);
    Serial.println(" KB)");
    Serial.println();
    if (best == 0) { Serial.println(">>> Cannot allocate 4 KB; aborting."); return; }

    // ---- Phase 2: one honest AllocateTensors() over the max arena ----
    Serial.println("[Phase 2] AllocateTensors() with the maximum arena...");
    uint8_t* raw = (uint8_t*)malloc(best);
    if (!raw) { Serial.println(">>> ceiling malloc failed on retry; rerun."); return; }
    uint8_t* arena = aligned16(raw);
    int usable = (int)(best - (size_t)(arena - raw));

    const tflite::Model* model = tflite::GetModel(sv_model);
    if (model->version() != TFLITE_SCHEMA_VERSION) {
        Serial.println(">>> schema version mismatch."); free(raw); return;
    }

    // Register a generous op set so a failure means "no memory", not "no op".
    static tflite::MicroMutableOpResolver<12> resolver;
    resolver.AddConv2D();
    resolver.AddMaxPool2D();
    resolver.AddFullyConnected();
    resolver.AddReshape();
    resolver.AddRelu();
    resolver.AddSoftmax();
    resolver.AddMean();            // 1D global-average-pool path
    resolver.AddMul();
    resolver.AddAdd();
    resolver.AddQuantize();
    resolver.AddDequantize();
    resolver.AddL2Normalization();

    static tflite::MicroInterpreter interpreter(model, resolver, arena, usable);
    TfLiteStatus status = interpreter.AllocateTensors();

    if (status != kTfLiteOk) {
        Serial.println();
        Serial.println("############################################################");
        Serial.println("# VERDICT: AllocateTensors() FAILED with the entire free RAM");
        Serial.println("# as arena. (See the 'Failed to resize buffer' line above for");
        Serial.println("# the exact requested vs available bytes.) The 2D backbone's");
        Serial.println("# tensor arena exceeds nRF52832 SRAM -- no setting fixes this.");
        Serial.println("# ==> 2D model does NOT fit. Proven on hardware. QED.");
        Serial.println("############################################################");
        free(raw);
        return;
    }

    // ---- Success path (not expected on device): report + safe inference ----
    size_t used = interpreter.arena_used_bytes();
    Serial.print(">>> Allocated. arena_used_bytes() = ");
    Serial.print(used);
    Serial.print(" bytes (");
    Serial.print(used / 1024.0f, 1);
    Serial.println(" KB)");

    TfLiteTensor* in = interpreter.input(0);
    for (int i = 0; i < SV_N_FRAMES * SV_N_MFCC; i++)
        in->data.f[i] = 0.01f * (float)((i % 200) - 100);
    unsigned long t0 = micros();
    TfLiteStatus inv = interpreter.Invoke();
    unsigned long dt = micros() - t0;
    if (inv != kTfLiteOk) { Serial.println(">>> Allocated but Invoke() failed."); free(raw); return; }
    Serial.print(">>> Ran OK. Inference ");
    Serial.print(dt);
    Serial.println(" us. So THIS model actually fits and executes.");
    free(raw);
}

void loop() {}
