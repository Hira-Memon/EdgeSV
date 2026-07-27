/*
 * Speaker Verification on Arduino Nicla Voice (nRF52832)
 * 
 * Receives MFCC features from laptop over serial,
 * runs TFLite Micro inference to extract speaker embeddings,
 * and performs enrollment/verification via cosine similarity.
 * 
 * Serial Protocol:
 *   'E' + [MFCC data]  -> Enroll (accumulate embedding)
 *   'F'                 -> Finalize enrollment (average accumulated embeddings)
 *   'V' + [MFCC data]  -> Verify against enrolled template
 *   'R'                 -> Reset enrollment
 *   'S'                 -> Status (print current state)
 *   'T'                 -> Time inference: benchmark T_phi_f over 100 runs
 * 
 * MFCC data: N_FRAMES * N_MFCC * 4 bytes (float32, little-endian)
 */

#include <ArduTFLite.h>
#include "sv_model.h"
#include "sv_constants.h"

// ============================================================
// Configuration
// ============================================================

// Tensor arena — working memory for TFLM inference
// Adjust if you get allocation errors (try increasing)
constexpr int kTensorArenaSize = 16000;
alignas(16) uint8_t tensor_arena[kTensorArenaSize];

// Maximum number of enrollment utterances
#define MAX_ENROLL_UTTS 5

// ============================================================
// Global state
// ============================================================

// Enrolled speaker template (averaged embedding)
float enrolled_embedding[SV_EMBEDDING_DIM] = {0};
bool is_enrolled = false;

// Enrollment accumulator
float enroll_accumulator[SV_EMBEDDING_DIM] = {0};
int enroll_count = 0;

// Input buffer for receiving MFCC data
float mfcc_input[SV_N_FRAMES * SV_N_MFCC];

// Output embedding buffer
float embedding[SV_EMBEDDING_DIM];

// ============================================================
// Math utilities
// ============================================================

float vector_norm(const float* vec, int len) {
    float sum = 0.0f;
    for (int i = 0; i < len; i++) {
        sum += vec[i] * vec[i];
    }
    return sqrtf(sum);
}

void l2_normalize(float* vec, int len) {
    float norm = vector_norm(vec, len) + 1e-8f;
    for (int i = 0; i < len; i++) {
        vec[i] /= norm;
    }
}

float cosine_similarity(const float* a, const float* b, int len) {
    float dot = 0.0f;
    float norm_a = 0.0f;
    float norm_b = 0.0f;
    for (int i = 0; i < len; i++) {
        dot += a[i] * b[i];
        norm_a += a[i] * a[i];
        norm_b += b[i] * b[i];
    }
    return dot / (sqrtf(norm_a) * sqrtf(norm_b) + 1e-8f);
}

// ============================================================
// Receive MFCC data over serial
// ============================================================

bool receive_mfcc_data() {
    /*
     * Receive N_FRAMES * N_MFCC float32 values as raw bytes.
     * Total bytes: 80 * 13 * 4 = 4160 bytes
     */
    const int total_bytes = SV_N_FRAMES * SV_N_MFCC * sizeof(float);
    uint8_t* buffer = (uint8_t*)mfcc_input;
    int received = 0;
    unsigned long start_time = millis();
    const unsigned long TIMEOUT_MS = 10000;  // 10 second timeout

    while (received < total_bytes) {
        if (Serial.available()) {
            buffer[received++] = Serial.read();
            start_time = millis();  // Reset timeout on data
        }
        if (millis() - start_time > TIMEOUT_MS) {
            Serial.print("ERROR: Timeout. Received ");
            Serial.print(received);
            Serial.print("/");
            Serial.println(total_bytes);
            return false;
        }
    }

    Serial.print("OK: Received ");
    Serial.print(received);
    Serial.println(" bytes");
    return true;
}

// ============================================================
// Run inference: MFCC -> embedding
// ============================================================

// Global: last measured pure-inference time (T_phi_f) in microseconds
volatile unsigned long last_inference_us = 0;

bool run_embedding_inference() {
    /*
     * Set input tensor with MFCC data,
     * run TFLM inference,
     * read output embedding,
     * L2-normalize the embedding.
     */

    // Set input tensor
    // ArduTFLite expects flat index: input[frame * N_MFCC + coeff]
    for (int i = 0; i < SV_N_FRAMES * SV_N_MFCC; i++) {
        modelSetInput(mfcc_input[i], i);
    }

    // --- Time ONLY the inference call (this is T_phi_f, the d-vector extractor) ---
    unsigned long t0 = micros();
    bool ok = modelRunInference();
    last_inference_us = micros() - t0;

    if (!ok) {
        Serial.println("ERROR: Inference failed!");
        return false;
    }

    // Read output embedding
    for (int i = 0; i < SV_EMBEDDING_DIM; i++) {
        embedding[i] = modelGetOutput(i);
    }

    // L2-normalize (the deployed model outputs raw embeddings)
    l2_normalize(embedding, SV_EMBEDDING_DIM);

    return true;
}

// ============================================================
// Inference-time benchmark (T_phi_f)
// ============================================================

void benchmark_inference(int n_runs) {
    /*
     * Runs modelRunInference() n_runs times on whatever is currently in
     * mfcc_input, timing ONLY the inference call each time. Reports mean,
     * min, and max in microseconds and milliseconds. This isolates T_phi_f
     * (the d-vector extractor), matching the paper's Table 6 measurement.
     *
     * Note: input is set once before the loop; we re-set it each iteration
     * to mirror the real pipeline, but only modelRunInference() is timed.
     */
    Serial.print("=== INFERENCE BENCHMARK (");
    Serial.print(n_runs);
    Serial.println(" runs) ===");

    unsigned long sum_us = 0;
    unsigned long min_us = 0xFFFFFFFF;
    unsigned long max_us = 0;

    for (int r = 0; r < n_runs; r++) {
        for (int i = 0; i < SV_N_FRAMES * SV_N_MFCC; i++) {
            modelSetInput(mfcc_input[i], i);
        }
        unsigned long t0 = micros();
        bool ok = modelRunInference();
        unsigned long dt = micros() - t0;
        if (!ok) {
            Serial.println("ERROR: inference failed during benchmark.");
            return;
        }
        sum_us += dt;
        if (dt < min_us) min_us = dt;
        if (dt > max_us) max_us = dt;
    }

    float mean_us = (float)sum_us / n_runs;
    Serial.print("  mean: "); Serial.print(mean_us, 1);
    Serial.print(" us ("); Serial.print(mean_us / 1000.0f, 3); Serial.println(" ms)");
    Serial.print("  min : "); Serial.print(min_us);
    Serial.print(" us, max: "); Serial.print(max_us); Serial.println(" us");
    Serial.println("=== END BENCHMARK ===");
}

// ============================================================
// Enrollment
// ============================================================

void handle_enroll() {
    if (enroll_count >= MAX_ENROLL_UTTS) {
        Serial.println("ERROR: Max enrollment utterances reached. Send 'F' to finalize or 'R' to reset.");
        return;
    }

    // Receive MFCC
    if (!receive_mfcc_data()) return;

    // Run inference
    if (!run_embedding_inference()) return;

    // Accumulate embedding
    for (int i = 0; i < SV_EMBEDDING_DIM; i++) {
        enroll_accumulator[i] += embedding[i];
    }
    enroll_count++;

    Serial.print("ENROLL OK: Utterance ");
    Serial.print(enroll_count);
    Serial.print("/");
    Serial.println(MAX_ENROLL_UTTS);

    // Print first few embedding values for debugging
    Serial.print("  Embedding[0:4]: ");
    for (int i = 0; i < 4; i++) {
        Serial.print(embedding[i], 4);
        Serial.print(" ");
    }
    Serial.println();
}

void finalize_enrollment() {
    if (enroll_count == 0) {
        Serial.println("ERROR: No enrollment data. Send 'E' + MFCC first.");
        return;
    }

    // Average the accumulated embeddings
    for (int i = 0; i < SV_EMBEDDING_DIM; i++) {
        enrolled_embedding[i] = enroll_accumulator[i] / enroll_count;
    }

    // L2-normalize the averaged embedding
    l2_normalize(enrolled_embedding, SV_EMBEDDING_DIM);

    is_enrolled = true;

    Serial.print("ENROLLED OK: Template created from ");
    Serial.print(enroll_count);
    Serial.println(" utterances.");

    // Print first few values for debugging
    Serial.print("  Template[0:4]: ");
    for (int i = 0; i < 4; i++) {
        Serial.print(enrolled_embedding[i], 4);
        Serial.print(" ");
    }
    Serial.println();
}

// ============================================================
// Verification
// ============================================================

void handle_verify() {
    if (!is_enrolled) {
        Serial.println("ERROR: No speaker enrolled. Enroll first.");
        return;
    }

    // Receive MFCC
    if (!receive_mfcc_data()) return;

    // Run inference
    if (!run_embedding_inference()) return;

    // Compute cosine similarity
    float similarity = cosine_similarity(embedding, enrolled_embedding, SV_EMBEDDING_DIM);

    // Decision
    bool accepted = similarity >= SV_THRESHOLD;

    Serial.print("VERIFY: similarity=");
    Serial.print(similarity, 4);
    Serial.print(", threshold=");
    Serial.print(SV_THRESHOLD, 4);
    Serial.print(", result=");
    Serial.println(accepted ? "ACCEPTED" : "REJECTED");
    Serial.print("  T_phi_f (this run): ");
    Serial.print(last_inference_us);
    Serial.print(" us (");
    Serial.print(last_inference_us / 1000.0f, 3);
    Serial.println(" ms)");
}

// ============================================================
// Reset
// ============================================================

void reset_enrollment() {
    is_enrolled = false;
    enroll_count = 0;
    memset(enrolled_embedding, 0, sizeof(enrolled_embedding));
    memset(enroll_accumulator, 0, sizeof(enroll_accumulator));
    Serial.println("RESET: Enrollment cleared.");
}

// ============================================================
// Setup & Loop
// ============================================================

void setup() {
    Serial.begin(115200);
    delay(3000);

    Serial.println("=================================");
    Serial.println("Speaker Verification - Nicla Voice");
    Serial.println("=================================");

    // Initialize TFLM
    Serial.println("Initializing TFLite Micro...");
    if (!modelInit(sv_model, tensor_arena, kTensorArenaSize)) {
        Serial.println("ERROR: Model initialization failed!");
        Serial.println("Try increasing kTensorArenaSize.");
        while (true);  // Halt
    }
    Serial.println("Model loaded OK.");

    Serial.print("  Model size: ");
    Serial.print(sv_model_len);
    Serial.println(" bytes");
    Serial.print("  Tensor arena: ");
    Serial.print(kTensorArenaSize);
    Serial.println(" bytes");
    Serial.print("  Input: ");
    Serial.print(SV_N_FRAMES);
    Serial.print(" x ");
    Serial.println(SV_N_MFCC);
    Serial.print("  Embedding dim: ");
    Serial.println(SV_EMBEDDING_DIM);
    Serial.print("  Threshold: ");
    Serial.println(SV_THRESHOLD, 4);

    Serial.println("\nReady. Commands: E(nroll), F(inalize), V(erify), R(eset), S(tatus), T(ime inference)");
}

void loop() {
    if (Serial.available()) {
        char cmd = Serial.read();

        switch (cmd) {
            case 'E':
            case 'e':
                handle_enroll();
                break;

            case 'F':
            case 'f':
                finalize_enrollment();
                break;

            case 'V':
            case 'v':
                handle_verify();
                break;

            case 'R':
            case 'r':
                reset_enrollment();
                break;

            case 'S':
            case 's':
                Serial.print("STATUS: enrolled=");
                Serial.print(is_enrolled ? "YES" : "NO");
                Serial.print(", enroll_count=");
                Serial.println(enroll_count);
                break;

            case 'T':
            case 't':
                // Benchmark T_phi_f. Fill the input buffer with a fixed
                // synthetic pattern (timing is data-independent for a fixed
                // model), then run inference many times.
                for (int i = 0; i < SV_N_FRAMES * SV_N_MFCC; i++) {
                    mfcc_input[i] = 0.01f * (float)((i % 200) - 100);
                }
                benchmark_inference(100);
                break;

            case '\n':
            case '\r':
                // Ignore newlines
                break;

            default:
                Serial.print("Unknown command: ");
                Serial.println(cmd);
                break;
        }
    }
}
