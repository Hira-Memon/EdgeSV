/*
 * Speaker Verification — STEP 1 — Arduino Nano 33 BLE (nRF52840)
 *
 * Ported from the Nicla Voice (nRF52832) sketch. Model, protocol and decision
 * logic are UNCHANGED so the deployed numbers are directly comparable; only
 * the host board and the reporting differ.
 *
 *   Nicla Voice : nRF52832, Cortex-M4F @ 64 MHz,  64 KB SRAM, 512 KB flash
 *   Nano 33 BLE : nRF52840, Cortex-M4F @ 64 MHz, 256 KB SRAM,   1 MB flash
 *
 * Same core, same clock, so T_phi_f should land close to the Nicla figure.
 * Any large difference is a flash-wait-state or cache effect, not compute,
 * and is worth investigating rather than reporting.
 *
 * Audio path: MFCC features still arrive from the laptop over serial. Moving
 * the front end on-board is Step 2 (separate sketch).
 *
 * Serial protocol (unchanged):
 *   'E' + [MFCC]  enroll (accumulate embedding)
 *   'F'           finalize enrollment (average + L2-normalise)
 *   'V' + [MFCC]  verify against enrolled template
 *   'R'           reset enrollment
 *   'S'           status
 *   'T'           benchmark T_phi_f over 100 runs
 *   'M'           memory report  (NEW — for the deployment table)
 *   'B'           full deployment report (NEW — one block to paste in the paper)
 *
 * MFCC data: SV_N_FRAMES * SV_N_MFCC * 4 bytes float32 little-endian = 4160 B
 */

#include <ArduTFLite.h>
#include "sv_model.h"
#include "sv_constants.h"

#if defined(ARDUINO_ARCH_MBED)
  #include "mbed_stats.h"
#endif

// ============================================================
// Build-set integrity
// ============================================================
// sv_model.h and sv_constants.h describe ONE trained model: its weights and
// the normalisation its input expects. A mismatched pair used to compile,
// boot and run — returning meaningless similarity scores with no error.
// make_headers.py stamps both with a shared SV_BUILD_ID so that mismatch is
// now a compile error.

#if defined(SV_BUILD_ID) && defined(SV_CONSTANTS_BUILD_ID)
  #define SV_HEADERS_STAMPED 1
  static_assert(SV_BUILD_ID == SV_CONSTANTS_BUILD_ID,
      "sv_model.h and sv_constants.h are from different runs. "
      "Regenerate both with make_headers.py.");
  static_assert(SV_MODEL_INPUT_FRAMES == SV_N_FRAMES,
      "Model expects a different frame count than sv_constants.h declares.");
  static_assert(SV_MODEL_INPUT_COEFFS == SV_N_MFCC,
      "Model expects a different coefficient count than sv_constants.h declares.");
  static_assert(SV_MODEL_EMBEDDING_DIM == SV_EMBEDDING_DIM,
      "Model output width differs from SV_EMBEDDING_DIM.");
#else
  #define SV_HEADERS_STAMPED 0
  #warning "Unstamped headers: model/constants pairing is UNVERIFIED. Regenerate with make_headers.py."
#endif

// ============================================================
// Configuration
// ============================================================

// Tensor arena — working memory for TFLM inference.
// TFLM reported "Requested: 20480, available 13984" with a 16000 B arena, so
// the Nicla's 16000 is NOT enough here. ArduTFLite does not propagate that
// failure — modelInit() still returns true — so the only symptom is
// unreliable inference. 32768 leaves clear headroom.
constexpr int kTensorArenaSize = 32768;
alignas(16) uint8_t tensor_arena[kTensorArenaSize];

#define MAX_ENROLL_UTTS 5

// ============================================================
// Global state
// ============================================================

float enrolled_embedding[SV_EMBEDDING_DIM] = {0};
bool  is_enrolled = false;

float enroll_accumulator[SV_EMBEDDING_DIM] = {0};
int   enroll_count = 0;

float mfcc_input[SV_N_FRAMES * SV_N_MFCC];
float embedding[SV_EMBEDDING_DIM];

volatile unsigned long last_inference_us = 0;

// ============================================================
// Math utilities
// ============================================================

float vector_norm(const float* vec, int len) {
    float sum = 0.0f;
    for (int i = 0; i < len; i++) sum += vec[i] * vec[i];
    return sqrtf(sum);
}

void l2_normalize(float* vec, int len) {
    float norm = vector_norm(vec, len) + 1e-8f;
    for (int i = 0; i < len; i++) vec[i] /= norm;
}

float cosine_similarity(const float* a, const float* b, int len) {
    float dot = 0.0f, norm_a = 0.0f, norm_b = 0.0f;
    for (int i = 0; i < len; i++) {
        dot    += a[i] * b[i];
        norm_a += a[i] * a[i];
        norm_b += b[i] * b[i];
    }
    return dot / (sqrtf(norm_a) * sqrtf(norm_b) + 1e-8f);
}

// ============================================================
// Memory reporting  (NEW — needed for "record deployed performance")
// ============================================================

// Static footprint of everything this sketch allocates at compile time.
// Not the same as peak RAM: the TFLM interpreter also places some structures
// on the stack, and the mbed RTOS reserves its own. Reported separately.
size_t static_footprint_bytes() {
    return sizeof(tensor_arena)
         + sizeof(mfcc_input)
         + sizeof(embedding)
         + sizeof(enrolled_embedding)
         + sizeof(enroll_accumulator);
}

// Printed at boot, so every serial log pasted into the paper says exactly
// which artefacts produced it.
void print_provenance() {
#if SV_HEADERS_STAMPED
    Serial.println(F("=== BUILD ==="));
    Serial.print(F("  build id  : 0x")); Serial.println(SV_BUILD_ID, HEX);
    Serial.print(F("  model sha : ")); Serial.println(F(SV_MODEL_SHA));
    Serial.print(F("  quant     : ")); Serial.println(F(SV_MODEL_QUANT));
    Serial.print(F("  input     : ")); Serial.print(SV_MODEL_INPUT_FRAMES);
    Serial.print(F(" x ")); Serial.print(SV_MODEL_INPUT_COEFFS);
    Serial.print(F(" -> ")); Serial.print(SV_MODEL_EMBEDDING_DIM);
    Serial.println(F("-d"));
    Serial.print(F("  threshold : ")); Serial.println(SV_THRESHOLD, 6);
#else
    Serial.println(F("=== BUILD: UNSTAMPED HEADERS ==="));
    Serial.println(F("  model/constants pairing is UNVERIFIED."));
    Serial.println(F("  Regenerate with make_headers.py before trusting results."));
    Serial.print(F("  threshold : ")); Serial.println(SV_THRESHOLD, 6);
#endif
}

void report_memory() {
    Serial.println(F("=== MEMORY ==="));
    Serial.print(F("  model (flash)      : "));
    Serial.print(sv_model_len);
    Serial.print(F(" B ("));
    Serial.print(sv_model_len / 1024.0f, 1);
    Serial.println(F(" KB)"));

    Serial.print(F("  tensor arena       : "));
    Serial.print(kTensorArenaSize);
    Serial.print(F(" B ("));
    Serial.print(kTensorArenaSize / 1024.0f, 1);
    Serial.println(F(" KB)"));

    Serial.print(F("  mfcc input buffer  : "));
    Serial.print(sizeof(mfcc_input));
    Serial.println(F(" B"));

    Serial.print(F("  embeddings+template: "));
    Serial.print(sizeof(embedding) + sizeof(enrolled_embedding)
                 + sizeof(enroll_accumulator));
    Serial.println(F(" B"));

    Serial.print(F("  STATIC SRAM total  : "));
    Serial.print(static_footprint_bytes());
    Serial.print(F(" B ("));
    Serial.print(static_footprint_bytes() / 1024.0f, 1);
    Serial.print(F(" KB) of 256 KB = "));
    Serial.print(100.0f * static_footprint_bytes() / (256.0f * 1024.0f), 1);
    Serial.println(F("%"));

#if defined(ARDUINO_ARCH_MBED)
    mbed_stats_heap_t heap;
    mbed_stats_heap_get(&heap);
    Serial.print(F("  heap current/max   : "));
    Serial.print(heap.current_size);
    Serial.print(F(" / "));
    Serial.print(heap.max_size);
    Serial.println(F(" B"));
#endif
    Serial.println(F("=== END MEMORY ==="));
}

// ============================================================
// Receive MFCC data over serial
// ============================================================

bool receive_mfcc_data() {
    const int total_bytes = SV_N_FRAMES * SV_N_MFCC * sizeof(float);
    uint8_t* buffer = (uint8_t*)mfcc_input;
    int received = 0;
    unsigned long start_time = millis();
    const unsigned long TIMEOUT_MS = 10000;

    while (received < total_bytes) {
        if (Serial.available()) {
            buffer[received++] = Serial.read();
            start_time = millis();
        }
        if (millis() - start_time > TIMEOUT_MS) {
            Serial.print(F("ERROR: Timeout. Received "));
            Serial.print(received);
            Serial.print(F("/"));
            Serial.println(total_bytes);
            Serial.println(F("  'E' and 'V' must be followed by 4160 bytes of"));
            Serial.println(F("  binary MFCC. Use sv_serial.py, not the Serial"));
            Serial.println(F("  Monitor. (Received 2 bytes = a stray CR+LF from"));
            Serial.println(F("  the Monitor's line ending.)"));
            return false;
        }
    }
    Serial.print(F("OK: Received "));
    Serial.print(received);
    Serial.println(F(" bytes"));
    return true;
}

// ============================================================
// Inference: MFCC -> embedding
// ============================================================

bool run_embedding_inference() {
    for (int i = 0; i < SV_N_FRAMES * SV_N_MFCC; i++) {
        modelSetInput(mfcc_input[i], i);
    }

    // Time ONLY the inference call. This is T_phi_f, the d-vector extractor,
    // excluding serial transfer, input tensor setting and L2 normalisation —
    // the same definition used for the Nicla measurement.
    unsigned long t0 = micros();
    bool ok = modelRunInference();
    last_inference_us = micros() - t0;

    if (!ok) {
        Serial.println(F("ERROR: Inference failed!"));
        return false;
    }

    for (int i = 0; i < SV_EMBEDDING_DIM; i++) {
        embedding[i] = modelGetOutput(i);
    }
    l2_normalize(embedding, SV_EMBEDDING_DIM);
    return true;
}

// ============================================================
// Inference-time benchmark (T_phi_f)
// ============================================================

void benchmark_inference(int n_runs) {
    Serial.print(F("=== INFERENCE BENCHMARK ("));
    Serial.print(n_runs);
    Serial.println(F(" runs) ==="));

    unsigned long sum_us = 0, min_us = 0xFFFFFFFF, max_us = 0;
    // Welford accumulators for a standard deviation, so the paper can quote
    // mean +- sd rather than a bare mean.
    double mean = 0.0, m2 = 0.0;

    for (int r = 0; r < n_runs; r++) {
        for (int i = 0; i < SV_N_FRAMES * SV_N_MFCC; i++) {
            modelSetInput(mfcc_input[i], i);
        }
        unsigned long t0 = micros();
        bool ok = modelRunInference();
        unsigned long dt = micros() - t0;
        if (!ok) {
            Serial.println(F("ERROR: inference failed during benchmark."));
            return;
        }
        sum_us += dt;
        if (dt < min_us) min_us = dt;
        if (dt > max_us) max_us = dt;
        double d = (double)dt - mean;
        mean += d / (r + 1);
        m2   += d * ((double)dt - mean);
    }

    float mean_us = (float)sum_us / n_runs;
    float sd_us   = (n_runs > 1) ? sqrtf((float)(m2 / (n_runs - 1))) : 0.0f;

    Serial.print(F("  mean: ")); Serial.print(mean_us, 1);
    Serial.print(F(" us (")); Serial.print(mean_us / 1000.0f, 3);
    Serial.println(F(" ms)"));
    Serial.print(F("  sd  : ")); Serial.print(sd_us, 1); Serial.println(F(" us"));
    Serial.print(F("  min : ")); Serial.print(min_us);
    Serial.print(F(" us, max: ")); Serial.print(max_us); Serial.println(F(" us"));
    Serial.println(F("=== END BENCHMARK ==="));
}

// ============================================================
// Enrollment / verification / reset
// ============================================================

void handle_enroll() {
    if (enroll_count >= MAX_ENROLL_UTTS) {
        Serial.println(F("ERROR: Max enrollment utterances reached. 'F' to finalize or 'R' to reset."));
        return;
    }
    if (!receive_mfcc_data()) return;
    if (!run_embedding_inference()) return;

    for (int i = 0; i < SV_EMBEDDING_DIM; i++) {
        enroll_accumulator[i] += embedding[i];
    }
    enroll_count++;

    Serial.print(F("ENROLL OK: Utterance "));
    Serial.print(enroll_count);
    Serial.print(F("/"));
    Serial.println(MAX_ENROLL_UTTS);
    Serial.print(F("  Embedding[0:4]: "));
    for (int i = 0; i < 4; i++) { Serial.print(embedding[i], 4); Serial.print(F(" ")); }
    Serial.println();
}

void finalize_enrollment() {
    if (enroll_count == 0) {
        Serial.println(F("ERROR: No enrollment data. Send 'E' + MFCC first."));
        return;
    }
    for (int i = 0; i < SV_EMBEDDING_DIM; i++) {
        enrolled_embedding[i] = enroll_accumulator[i] / enroll_count;
    }
    l2_normalize(enrolled_embedding, SV_EMBEDDING_DIM);
    is_enrolled = true;

    Serial.print(F("ENROLLED OK: Template from "));
    Serial.print(enroll_count);
    Serial.println(F(" utterances."));
    Serial.print(F("  Template[0:4]: "));
    for (int i = 0; i < 4; i++) { Serial.print(enrolled_embedding[i], 4); Serial.print(F(" ")); }
    Serial.println();
}

void handle_verify() {
    if (!is_enrolled) {
        Serial.println(F("ERROR: No speaker enrolled. Enroll first."));
        return;
    }
    if (!receive_mfcc_data()) return;
    if (!run_embedding_inference()) return;

    float similarity = cosine_similarity(embedding, enrolled_embedding, SV_EMBEDDING_DIM);
    bool accepted = similarity >= SV_THRESHOLD;

    Serial.print(F("VERIFY: similarity="));
    Serial.print(similarity, 4);
    Serial.print(F(", threshold="));
    Serial.print(SV_THRESHOLD, 4);
    Serial.print(F(", result="));
    Serial.println(accepted ? F("ACCEPTED") : F("REJECTED"));
    Serial.print(F("  T_phi_f (this run): "));
    Serial.print(last_inference_us);
    Serial.print(F(" us ("));
    Serial.print(last_inference_us / 1000.0f, 3);
    Serial.println(F(" ms)"));
}

void reset_enrollment() {
    is_enrolled = false;
    enroll_count = 0;
    memset(enrolled_embedding, 0, sizeof(enrolled_embedding));
    memset(enroll_accumulator, 0, sizeof(enroll_accumulator));
    Serial.println(F("RESET: Enrollment cleared."));
}

// ============================================================
// Full deployment report — one block to paste into the paper
// ============================================================

void deployment_report() {
    Serial.println(F("\n########## DEPLOYMENT REPORT ##########"));
    Serial.println(F("board      : Arduino Nano 33 BLE (nRF52840)"));
    Serial.println(F("core       : Cortex-M4F @ 64 MHz"));
    Serial.println(F("SRAM/flash : 256 KB / 1 MB"));
    Serial.print  (F("stage      : STEP 1 (MFCC over serial, inference+cosine+decision on-board)\n"));
    Serial.print  (F("input      : ")); Serial.print(SV_N_FRAMES);
    Serial.print  (F(" x ")); Serial.print(SV_N_MFCC);
    Serial.print  (F(" MFCC, ")); Serial.print(SV_N_FRAMES * SV_N_MFCC * 4);
    Serial.println(F(" B float32"));
    Serial.print  (F("embedding  : ")); Serial.println(SV_EMBEDDING_DIM);
    Serial.print  (F("threshold  : ")); Serial.println(SV_THRESHOLD, 6);
    report_memory();
    for (int i = 0; i < SV_N_FRAMES * SV_N_MFCC; i++) {
        mfcc_input[i] = 0.01f * (float)((i % 200) - 100);
    }
    benchmark_inference(100);
    Serial.println(F("########## END REPORT ##########\n"));
}

// ============================================================
// Setup & Loop
// ============================================================

void setup() {
    Serial.begin(115200);
    delay(3000);

    Serial.println(F("========================================"));
    Serial.println(F("Speaker Verification - Nano 33 BLE"));
    Serial.println(F("STEP 1: inference + cosine + decision"));
    Serial.println(F("========================================"));

    Serial.println(F("Initializing TFLite Micro..."));
    if (!modelInit(sv_model, tensor_arena, kTensorArenaSize)) {
        Serial.println(F("ERROR: Model initialization failed!"));
        Serial.println(F("Raise kTensorArenaSize (the Nano has 256 KB, so there is room)."));
        while (true);
    }
    Serial.println(F("Model loaded OK."));

    print_provenance();
    report_memory();

    Serial.print(F("  Input: "));
    Serial.print(SV_N_FRAMES); Serial.print(F(" x ")); Serial.println(SV_N_MFCC);
    Serial.print(F("  Embedding dim: ")); Serial.println(SV_EMBEDDING_DIM);
    Serial.print(F("  Threshold: ")); Serial.println(SV_THRESHOLD, 4);

    Serial.println(F("\nReady."));
    Serial.println(F("  From sv_serial.py : E(nroll)  V(erify)   <- these need 4160 B of MFCC"));
    Serial.println(F("  From Serial Monitor: F R S T M B         <- set line ending to 'No line ending'"));
}

void loop() {
    if (Serial.available()) {
        char cmd = Serial.read();
        switch (cmd) {
            case 'E': case 'e': handle_enroll();       break;
            case 'F': case 'f': finalize_enrollment(); break;
            case 'V': case 'v': handle_verify();       break;
            case 'R': case 'r': reset_enrollment();    break;
            case 'M': case 'm': report_memory();       break;
            case 'B': case 'b': deployment_report();   break;

            case 'S': case 's':
                Serial.print(F("STATUS: enrolled="));
                Serial.print(is_enrolled ? F("YES") : F("NO"));
                Serial.print(F(", enroll_count="));
                Serial.println(enroll_count);
                break;

            case 'T': case 't':
                for (int i = 0; i < SV_N_FRAMES * SV_N_MFCC; i++) {
                    mfcc_input[i] = 0.01f * (float)((i % 200) - 100);
                }
                benchmark_inference(100);
                break;

            case '\n': case '\r': break;

            default:
                Serial.print(F("Unknown command: "));
                Serial.println(cmd);
                break;
        }
    }
}
