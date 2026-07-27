/*
 * sv_arena_sweep.ino
 * ============================================================
 * EMPIRICAL FIT TEST for the 2D / TinySV backbone on the
 * Arduino Nicla Voice (nRF52832, 64 KB SRAM).
 *
 * Goal: prove ON HARDWARE that the 2D d-vector model cannot be
 * allocated, rather than claiming it theoretically.
 *
 * Method (single, clean measurement):
 *   Phase 1 - Probe malloc upward to find the largest arena the
 *             chip can actually hand out at runtime = the free-RAM
 *             ceiling (RAM left after Mbed OS + globals + stack).
 *   Phase 2 - Call modelInit() ONCE with a buffer of that maximum
 *             size. If TFLite Micro cannot allocate the model's
 *             tensors even when given ALL free RAM, the model
 *             provably does not fit. modelInit is called exactly
 *             once, so there are no interpreter re-entrancy issues.
 *   Phase 3 - If (unexpectedly) it allocates, run one real inference
 *             so "it fits" means "it actually executes", not just
 *             "it allocated".
 *
 * To run:
 *   1) Generate sv_model.h from a 2D tflite (make_sv_model_h.py,
 *      e.g. dvector_2d_arcface_dynamic.tflite).
 *   2) Use sv_constants_2d_arcface.h renamed to sv_constants.h
 *      (SV_EMBEDDING_DIM = 448).
 *   3) Put both headers next to this sketch, build, flash, open
 *      Serial Monitor at 115200, and record the output.
 * ============================================================
 */

#include <ArduTFLite.h>
#include <stdlib.h>
#include "sv_model.h"       // 2D model bytes  (sv_model / sv_model_len)
#include "sv_constants.h"   // 2D constants    (SV_EMBEDDING_DIM = 448)

// Probe range for the free-RAM ceiling. nRF52832 has 64 KB SRAM total;
// after Mbed OS + globals + stack only a fraction is free heap.
static const size_t PROBE_START = 4096;    // 4 KB
static const size_t PROBE_MAX   = 96000;   // well above physical RAM on purpose
static const size_t PROBE_STEP  = 2048;    // 2 KB granularity

float mfcc_input[SV_N_FRAMES * SV_N_MFCC];
float embedding[SV_EMBEDDING_DIM];

// Return a 16-byte-aligned pointer inside a malloc'd block (TFLM wants alignment).
static uint8_t* aligned16(uint8_t* p) {
    uintptr_t a = ((uintptr_t)p + 15u) & ~(uintptr_t)15u;
    return (uint8_t*)a;
}

void setup() {
    Serial.begin(115200);
    delay(3000);

    Serial.println("======================================================");
    Serial.println(" 2D BACKBONE FIT TEST  (Nicla Voice / nRF52832, 64 KB)");
    Serial.println("======================================================");
    Serial.print("Model size in flash : ");
    Serial.print(sv_model_len);
    Serial.print(" bytes (");
    Serial.print(sv_model_len / 1024.0f, 1);
    Serial.println(" KB)   <-- fits in 512 KB flash, not the problem");
    Serial.print("Embedding dim       : ");
    Serial.println(SV_EMBEDDING_DIM);
    Serial.println();

    // ---- Phase 1: find the free-RAM ceiling via malloc probing ----
    Serial.println("[Phase 1] Probing largest allocatable arena (free RAM)...");
    size_t best = 0;
    for (size_t s = PROBE_START; s <= PROBE_MAX; s += PROBE_STEP) {
        void* b = malloc(s);
        if (b) {
            best = s;
            free(b);
        } else {
            break;  // first failure = we passed the ceiling
        }
    }
    Serial.print("  Largest single malloc succeeded at: ");
    Serial.print(best);
    Serial.print(" bytes (");
    Serial.print(best / 1024.0f, 1);
    Serial.println(" KB)");
    Serial.println("  ^ This is the practical RAM ceiling for the tensor arena.");
    Serial.println();

    if (best == 0) {
        Serial.println(">>> Could not allocate even 4 KB. Something else is wrong.");
        return;
    }

    // ---- Phase 2: one modelInit attempt with the maximum arena ----
    Serial.println("[Phase 2] Calling modelInit() ONCE with the maximum arena...");
    uint8_t* raw = (uint8_t*)malloc(best);
    if (!raw) {
        Serial.println(">>> malloc of the ceiling size failed on retry (fragmentation).");
        Serial.println(">>> Re-run; the Phase 1 number still stands as the ceiling.");
        return;
    }
    uint8_t* arena = aligned16(raw);
    size_t usable = best - (size_t)(arena - raw);

    Serial.print("  Handing TFLite Micro an arena of ");
    Serial.print(usable);
    Serial.println(" bytes (all the RAM there is).");

    bool ok = modelInit(sv_model, arena, (int)usable);

    if (!ok) {
        Serial.println();
        Serial.println("############################################################");
        Serial.println("# RESULT: modelInit FAILED with the ENTIRE free RAM as arena.");
        Serial.println("# The 2D backbone's tensor arena requirement exceeds the");
        Serial.println("# nRF52832's available SRAM. No arena setting can fix this.");
        Serial.println("# ==> The 2D model does NOT fit on this device. QED.");
        Serial.println("############################################################");
        free(raw);
        return;
    }

    // ---- Phase 3: it allocated - confirm it actually runs ----
    Serial.println("  Unexpected: modelInit SUCCEEDED. Running a real inference...");
    for (int i = 0; i < SV_N_FRAMES * SV_N_MFCC; i++) {
        modelSetInput(0.01f * (float)((i % 200) - 100), i);
    }
    unsigned long t0 = micros();
    bool ran = modelRunInference();
    unsigned long dt = micros() - t0;
    if (!ran) {
        Serial.println(">>> Allocated but inference FAILED (still effectively unusable).");
        free(raw);
        return;
    }
    for (int i = 0; i < SV_EMBEDDING_DIM; i++) embedding[i] = modelGetOutput(i);
    Serial.print(">>> 2D model RAN. Inference time: ");
    Serial.print(dt);
    Serial.print(" us. Minimum arena that worked <= ");
    Serial.print(usable);
    Serial.println(" bytes.");
    free(raw);
}

void loop() {
    // one-shot test; nothing to do
}
