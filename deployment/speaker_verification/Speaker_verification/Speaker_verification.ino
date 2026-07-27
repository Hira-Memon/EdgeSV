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
 *   'T'                 -> Test: capture audio via NDP and print diagnostics
 *
 * MFCC data: N_FRAMES * N_MFCC * 4 bytes (float32, little-endian)
 */

#include <ArduTFLite.h>
#include <NDP.h>   // provides NDP object on Nicla Voice
#include "sv_model.h"
#include "sv_constants.h"

// ============================================================
// Configuration
// ============================================================

constexpr int kTensorArenaSize = 16000;
alignas(16) uint8_t tensor_arena[kTensorArenaSize];

#define MAX_ENROLL_UTTS 5

// Audio capture buffer for NDP diagnostic.
// extractData() works on raw bytes (uint8_t*).
// 512 bytes = 256 x 16-bit samples = 16 ms of audio at 16 kHz.
// Small enough to fit comfortably in spare RAM.
#define AUDIO_TEST_BYTES 512
uint8_t audio_test_buf[AUDIO_TEST_BYTES];

// ============================================================
// Global state
// ============================================================

float enrolled_embedding[SV_EMBEDDING_DIM] = {0};
bool is_enrolled = false;

float enroll_accumulator[SV_EMBEDDING_DIM] = {0};
int enroll_count = 0;

float mfcc_input[SV_N_FRAMES * SV_N_MFCC];
float embedding[SV_EMBEDDING_DIM];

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
// NDP AUDIO DIAGNOSTIC  — command 'T'
// ============================================================

void test_ndp_audio() {
    Serial.println("=== NDP AUDIO DIAGNOSTIC ===");

    // Real NDPClass signature:
    //   int extractData(uint8_t *data, unsigned int *len)
    // 'len' is passed as a pointer; on entry it holds the buffer size,
    // on return the library writes how many bytes were actually filled.
    unsigned int bytes_filled = AUDIO_TEST_BYTES;
    int result = NDP.extractData(audio_test_buf, &bytes_filled);

    if (result != 0) {
        Serial.print("FAIL: NDP.extractData() returned error code ");
        Serial.println(result);
        Serial.println(">> Raw PCM extraction not available via this API.");
        Serial.println(">> On-device MFCC via NDP is not feasible.");
        Serial.println(">> Recommended path: CMSIS-DSP MFCC on nRF52832, or keep laptop MFCC.");
        Serial.println("=== END DIAGNOSTIC ===");
        return;
    }

    Serial.println("OK: extractData() succeeded.");
    Serial.print("  Bytes requested : "); Serial.println(AUDIO_TEST_BYTES);
    Serial.print("  Bytes filled    : "); Serial.println(bytes_filled);

    if (bytes_filled == 0) {
        Serial.println("WARNING: 0 bytes returned. NDP may not be streaming audio yet.");
        Serial.println(">> Try calling NDP.begin() with a firmware file first.");
        Serial.println("=== END DIAGNOSTIC ===");
        return;
    }

    // Treat the raw bytes as int16_t samples for statistics
    int16_t* samples = (int16_t*)audio_test_buf;
    int num_samples = bytes_filled / 2;

    int32_t sum = 0;
    int16_t mn = samples[0], mx = samples[0];
    for (int i = 0; i < num_samples; i++) {
        sum += samples[i];
        if (samples[i] < mn) mn = samples[i];
        if (samples[i] > mx) mx = samples[i];
    }
    float mean_val = (float)sum / num_samples;

    Serial.print("  Samples (16-bit): "); Serial.println(num_samples);
    Serial.print("  Min             : "); Serial.println(mn);
    Serial.print("  Max             : "); Serial.println(mx);
    Serial.print("  Mean            : "); Serial.println(mean_val, 2);

    Serial.print("  First 16 (int16): ");
    for (int i = 0; i < min(16, num_samples); i++) {
        Serial.print(samples[i]); Serial.print(" ");
    }
    Serial.println();

    if (mn == 0 && mx == 0) {
        Serial.println("WARNING: All samples zero — microphone not streaming.");
        Serial.println(">> NDP firmware may need to be loaded first.");
    } else {
        Serial.println(">> Non-zero audio received — NDP PCM extraction is viable!");
        Serial.println(">> Next step: larger buffer + CMSIS-DSP MFCC computation.");
    }

    Serial.println("=== END DIAGNOSTIC ===");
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

bool run_embedding_inference() {
    for (int i = 0; i < SV_N_FRAMES * SV_N_MFCC; i++) {
        modelSetInput(mfcc_input[i], i);
    }
    if (!modelRunInference()) {
        Serial.println("ERROR: Inference failed!");
        return false;
    }
    for (int i = 0; i < SV_EMBEDDING_DIM; i++) {
        embedding[i] = modelGetOutput(i);
    }
    l2_normalize(embedding, SV_EMBEDDING_DIM);
    return true;
}

// ============================================================
// Enrollment
// ============================================================

void handle_enroll() {
    if (enroll_count >= MAX_ENROLL_UTTS) {
        Serial.println("ERROR: Max enrollment utterances reached. Send 'F' to finalize or 'R' to reset.");
        return;
    }
    if (!receive_mfcc_data()) return;
    if (!run_embedding_inference()) return;

    for (int i = 0; i < SV_EMBEDDING_DIM; i++)
        enroll_accumulator[i] += embedding[i];
    enroll_count++;

    Serial.print("ENROLL OK: Utterance ");
    Serial.print(enroll_count);
    Serial.print("/");
    Serial.println(MAX_ENROLL_UTTS);

    Serial.print("  Embedding[0:4]: ");
    for (int i = 0; i < 4; i++) { Serial.print(embedding[i], 4); Serial.print(" "); }
    Serial.println();
}

void finalize_enrollment() {
    if (enroll_count == 0) {
        Serial.println("ERROR: No enrollment data. Send 'E' + MFCC first.");
        return;
    }
    for (int i = 0; i < SV_EMBEDDING_DIM; i++)
        enrolled_embedding[i] = enroll_accumulator[i] / enroll_count;
    l2_normalize(enrolled_embedding, SV_EMBEDDING_DIM);
    is_enrolled = true;

    Serial.print("ENROLLED OK: Template created from ");
    Serial.print(enroll_count);
    Serial.println(" utterances.");

    Serial.print("  Template[0:4]: ");
    for (int i = 0; i < 4; i++) { Serial.print(enrolled_embedding[i], 4); Serial.print(" "); }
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
    if (!receive_mfcc_data()) return;
    if (!run_embedding_inference()) return;

    float similarity = cosine_similarity(embedding, enrolled_embedding, SV_EMBEDDING_DIM);
    bool accepted = similarity >= SV_THRESHOLD;

    Serial.print("VERIFY: similarity=");
    Serial.print(similarity, 4);
    Serial.print(", threshold=");
    Serial.print(SV_THRESHOLD, 4);
    Serial.print(", result=");
    Serial.println(accepted ? "ACCEPTED" : "REJECTED");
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

    // NDP.begin() requires a firmware filename (loaded from flash).
    // We pass nullptr here just to test if the library initialises.
    // If this fails it only affects the 'T' diagnostic — enroll/verify still work.
    int ndp_status = NDP.begin("mcu_fw_120_v91.synpkg");  // default Nicla Voice firmware name
    if (ndp_status != 0) {
        Serial.print("WARNING: NDP.begin() returned ");
        Serial.print(ndp_status);
        Serial.println(". Audio diagnostic ('T') may not work.");
        Serial.println("         Existing enroll/verify flow is unaffected.");
    } else {
        Serial.println("NDP initialised OK.");
    }

    Serial.println("Initializing TFLite Micro...");
    if (!modelInit(sv_model, tensor_arena, kTensorArenaSize)) {
        Serial.println("ERROR: Model initialization failed!");
        Serial.println("Try increasing kTensorArenaSize.");
        while (true);
    }
    Serial.println("Model loaded OK.");

    Serial.print("  Model size: ");    Serial.print(sv_model_len); Serial.println(" bytes");
    Serial.print("  Tensor arena: ");  Serial.print(kTensorArenaSize); Serial.println(" bytes");
    Serial.print("  Input: ");         Serial.print(SV_N_FRAMES); Serial.print(" x "); Serial.println(SV_N_MFCC);
    Serial.print("  Embedding dim: "); Serial.println(SV_EMBEDDING_DIM);
    Serial.print("  Threshold: ");     Serial.println(SV_THRESHOLD, 4);

    Serial.println("\nReady. Commands: E(nroll), F(inalize), V(erify), R(eset), S(tatus), T(est NDP audio)");
}

void loop() {
    if (Serial.available()) {
        char cmd = Serial.read();
        switch (cmd) {
            case 'E': case 'e': handle_enroll();       break;
            case 'F': case 'f': finalize_enrollment(); break;
            case 'V': case 'v': handle_verify();       break;
            case 'R': case 'r': reset_enrollment();    break;
            case 'T': case 't': test_ndp_audio();      break;
            case 'S': case 's':
                Serial.print("STATUS: enrolled=");
                Serial.print(is_enrolled ? "YES" : "NO");
                Serial.print(", enroll_count=");
                Serial.println(enroll_count);
                break;
            case '\n': case '\r': break;
            default:
                Serial.print("Unknown command: ");
                Serial.println(cmd);
                break;
        }
    }
}
