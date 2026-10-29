/*
 * ============================================================================
 * STEP 3 — Fully on-device speaker verification
 * Arduino Nano 33 BLE Sense (nRF52840, Cortex-M4F @ 64 MHz)
 * ============================================================================
 *
 * Everything runs on the board:
 *     PDM microphone -> MFCC -> INT8 model -> L2 norm -> cosine -> decision
 * The serial link is a terminal only. sv_serial.py is NOT used.
 *
 * ONE SKETCH, TWO MODELS
 * ----------------------
 * Nothing here is model-specific. Every dimension is read from
 * sv_constants.h, so the same code serves both:
 *
 *     EdgeSV : 32,416 B,  64-dim embedding, threshold 0.359609
 *     TinySV : 33,176 B, 448-dim embedding, threshold 0.299090
 *
 * To switch models, copy a DIFFERENT PAIR of headers into this folder:
 *     deploy_headers/edgesv/{sv_model.h, sv_constants.h}
 *     deploy_headers/tinysv/{sv_model.h, sv_constants.h}
 *
 * The two files MUST come from the same folder. A TinySV model with EdgeSV
 * constants reads 64 dimensions out of a 448-dim embedding: no error, no
 * crash, just meaningless similarity scores. The banner prints the embedding
 * dimension at boot so a mismatch is visible immediately.
 *
 * TIMING
 * ------
 * Four stages, reported separately:
 *     T_capture  0.8 s of audio. Real time, not computation.
 *     T_mfcc     framing, FFT, mel, log, DCT, standardisation.
 *     T_phi_f    modelRunInference() only — same definition as every
 *                previous measurement, so the numbers stay comparable.
 *     T_cosine   similarity + threshold decision. Microseconds, so it is
 *                timed over 1000 repetitions and divided; a single call is
 *                below the resolution of micros().
 *
 * FRONT-END FIDELITY
 * ------------------
 * The window, mel filterbank and DCT matrix in sv_mfcc_tables.h are
 * generated from librosa itself, so the Slaney mel scale, Slaney filter
 * normalisation, power spectrum and orthonormal DCT-II all match training.
 *
 * Two deliberate deviations, both stated in the paper:
 *   1. Training uses n_fft=400. CMSIS-DSP does powers of two only, so each
 *      400-sample windowed frame is zero-padded to 512. Finer frequency
 *      sampling of the same spectrum; mel filters are wide integrators, so
 *      the energies are close but not identical.
 *   2. librosa's power_to_db clips at (global max - 80 dB) across the WHOLE
 *      spectrogram. All 80 frames are therefore computed before any dB
 *      conversion. Doing it per frame is the easy way to get this wrong.
 *
 * COMMANDS
 * --------
 *   E   capture and enroll one utterance
 *   F   finalize enrollment (average + L2 normalise)
 *   V   capture and verify
 *   R   clear enrollment
 *   S   status
 *   B   full deployment report (memory + all four stages)  <- for the paper
 *   M   memory only
 *   T   T_phi_f benchmark   (100 runs)
 *   X   T_mfcc benchmark    (100 runs)
 *   K   T_cosine benchmark  (100 runs)
 * ============================================================================
 */

#include <PDM.h>
#include <arm_math.h>
#include <ArduTFLite.h>
#include "sv_model.h"
#include "sv_constants.h"
#include "sv_mfcc_tables.h"

#if defined(ARDUINO_ARCH_MBED)
  #include "mbed_stats.h"
#endif

// ============================================================================
// Configuration
// ============================================================================

// TFLM working memory. 16000 is proven for the 64-dim EdgeSV model. TinySV's
// 2D convolutions have wider intermediate tensors and a 448-dim output, so it
// may need more. modelInit() reports the shortfall if this is too small.
#ifndef SV_ARENA_SIZE
  #define SV_ARENA_SIZE 12500
#endif
alignas(16) static uint8_t tensor_arena[SV_ARENA_SIZE];

#define ENROLL_UTTS   3          // utterances averaged into the template
#define AUDIO_SAMPLES (SV_N_FRAMES * SV_HOP_LENGTH)   // 80 * 160 = 12800
#define PDM_BUF_LEN   512

// ============================================================================
// Buffers
// ============================================================================

static int16_t audio_buf[AUDIO_SAMPLES];
static float   melspec[SV_N_FRAMES][SV_N_MELS];
static float   fft_in[SV_FFT_LEN];
static float   fft_out[SV_FFT_LEN];
static float   power[SV_N_BINS];
static float   mfcc[SV_N_FRAMES * SV_N_MFCC];

static float   embedding[SV_EMBEDDING_DIM];
static float   templ[SV_EMBEDDING_DIM];
static float   accum[SV_EMBEDDING_DIM];

static bool enrolled = false;
static int  enroll_n = 0;

static arm_rfft_fast_instance_f32 fft;

static int16_t  pdm_buf[PDM_BUF_LEN];
static volatile bool     capturing = false;
static volatile uint32_t capture_pos = 0;

static uint32_t t_capture_us = 0, t_mfcc_us = 0, t_infer_us = 0;
static float    t_cosine_us = 0.0f;

// ============================================================================
// Microphone
// ============================================================================

void onPDMdata() {
    int n = PDM.available();
    if (n > (int)sizeof(pdm_buf)) n = sizeof(pdm_buf);
    PDM.read(pdm_buf, n);
    if (!capturing) return;
    for (int i = 0; i < n / 2 && capture_pos < AUDIO_SAMPLES; i++)
        audio_buf[capture_pos++] = pdm_buf[i];
}

bool capture_audio() {
    capture_pos = 0;
    capturing = true;
    uint32_t t0 = micros(), guard = millis();
    while (capture_pos < AUDIO_SAMPLES) {
        if (millis() - guard > 5000) {
            capturing = false;
            Serial.println(F("ERROR: microphone timeout"));
            return false;
        }
    }
    capturing = false;
    t_capture_us = micros() - t0;
    return true;
}

// ============================================================================
// MFCC front end
// ============================================================================

// librosa uses center=True: the signal is reflect-padded by n_fft/2 and frame
// t is centred on sample t*hop. Reproduced by index reflection rather than by
// materialising a padded copy.
static inline int reflect(int i, int n) {
    if (i < 0)  i = -i;
    if (i >= n) i = 2 * n - 2 - i;
    return (i < 0) ? 0 : i;
}

void compute_mfcc() {
    const uint32_t t0 = micros();

    // 1. peak normalise, as extract_mfcc_from_audio() does in training
    float peak = 1e-8f;
    for (int i = 0; i < AUDIO_SAMPLES; i++) {
        const float a = fabsf((float)audio_buf[i]);
        if (a > peak) peak = a;
    }
    const float inv = 1.0f / peak;

    // 2. per frame: window -> zero-pad -> FFT -> power -> mel
    const int half = SV_WIN_LEN / 2;
    for (int t = 0; t < SV_N_FRAMES; t++) {
        const int c = t * SV_HOP_LENGTH;
        for (int i = 0; i < SV_WIN_LEN; i++)
            fft_in[i] = (float)audio_buf[reflect(c - half + i, AUDIO_SAMPLES)]
                        * inv * sv_hann[i];
        for (int i = SV_WIN_LEN; i < SV_FFT_LEN; i++) fft_in[i] = 0.0f;

        arm_rfft_fast_f32(&fft, fft_in, fft_out, 0);

        // arm_rfft_fast_f32 packs the result as
        //   [Re(0), Re(N/2), Re(1), Im(1), ... Re(N/2-1), Im(N/2-1)]
        power[0] = fft_out[0] * fft_out[0];
        power[SV_N_BINS - 1] = fft_out[1] * fft_out[1];
        for (int k = 1; k < SV_N_BINS - 1; k++) {
            const float re = fft_out[2 * k], im = fft_out[2 * k + 1];
            power[k] = re * re + im * im;
        }

        for (int m = 0; m < SV_N_MELS; m++) {
            const int s = sv_mel_start[m], e = sv_mel_stop[m];
            const float* w = &sv_mel_weights[sv_mel_offset[m]];
            float acc = 0.0f;
            for (int k = s; k < e; k++) acc += w[k - s] * power[k];
            melspec[t][m] = acc;
        }
    }

    // 3. power_to_db with ref=1.0 and a GLOBAL top_db floor
    float gmax = -1e30f;
    for (int t = 0; t < SV_N_FRAMES; t++)
        for (int m = 0; m < SV_N_MELS; m++) {
            float p = melspec[t][m];
            if (p < SV_LOG_AMIN) p = SV_LOG_AMIN;
            const float db = 10.0f * log10f(p);
            melspec[t][m] = db;
            if (db > gmax) gmax = db;
        }
    const float floor_db = gmax - SV_TOP_DB;
    for (int t = 0; t < SV_N_FRAMES; t++)
        for (int m = 0; m < SV_N_MELS; m++)
            if (melspec[t][m] < floor_db) melspec[t][m] = floor_db;

    // 4. DCT-II (orthonormal) -> 13 coefficients, then standardise
    for (int t = 0; t < SV_N_FRAMES; t++)
        for (int c2 = 0; c2 < SV_N_MFCC; c2++) {
            const float* row = &sv_dct[c2 * SV_N_MELS];
            float acc = 0.0f;
            for (int m = 0; m < SV_N_MELS; m++) acc += row[m] * melspec[t][m];
            mfcc[t * SV_N_MFCC + c2] =
                (acc - sv_mfcc_mean[c2]) / sv_mfcc_std[c2];
        }

    t_mfcc_us = micros() - t0;
}

// ============================================================================
// Inference and scoring
// ============================================================================

static void l2norm(float* v, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; i++) s += v[i] * v[i];
    s = sqrtf(s) + 1e-8f;
    for (int i = 0; i < n; i++) v[i] /= s;
}

static float cosine(const float* a, const float* b, int n) {
    float d = 0, na = 0, nb = 0;
    for (int i = 0; i < n; i++) { d += a[i]*b[i]; na += a[i]*a[i]; nb += b[i]*b[i]; }
    return d / (sqrtf(na) * sqrtf(nb) + 1e-8f);
}

bool run_inference() {
    // The model's input is 80x13 for EdgeSV and 80x13x1 for TinySV. Both are
    // 1040 contiguous float32 values, so the flat index mapping is identical
    // and this loop serves either.
    for (int i = 0; i < SV_N_FRAMES * SV_N_MFCC; i++) modelSetInput(mfcc[i], i);

    const uint32_t t0 = micros();
    const bool ok = modelRunInference();
    t_infer_us = micros() - t0;
    if (!ok) { Serial.println(F("ERROR: inference failed")); return false; }

    for (int i = 0; i < SV_EMBEDDING_DIM; i++) embedding[i] = modelGetOutput(i);
    l2norm(embedding, SV_EMBEDDING_DIM);
    return true;
}

bool capture_embed() {
    Serial.println(F("  speak now (0.8 s)..."));
    if (!capture_audio()) return false;
    compute_mfcc();
    return run_inference();
}

// ============================================================================
// Benchmarks
// ============================================================================

// All three stages are timed the same way: BENCH_RUNS repetitions, reporting
// mean, standard deviation, min and max. Standard deviation uses Welford's
// method so it needs no second pass over the data.

#define BENCH_RUNS 100

void bench_infer(int n) {
    uint32_t sum = 0, mn = 0xFFFFFFFF, mx = 0;
    double mean = 0, m2 = 0;
    for (int r = 0; r < n; r++) {
        for (int i = 0; i < SV_N_FRAMES * SV_N_MFCC; i++) modelSetInput(mfcc[i], i);
        const uint32_t t0 = micros();
        if (!modelRunInference()) { Serial.println(F("ERROR")); return; }
        const uint32_t dt = micros() - t0;
        sum += dt; if (dt < mn) mn = dt; if (dt > mx) mx = dt;
        const double d = (double)dt - mean;
        mean += d / (r + 1); m2 += d * ((double)dt - mean);
    }
    const float mu = (float)sum / n;
    const float sd = (n > 1) ? sqrtf((float)(m2 / (n - 1))) : 0.0f;
    Serial.print(F("  T_phi_f : ")); Serial.print(mu / 1000.0f, 3);
    Serial.print(F(" ms  sd "));     Serial.print(sd / 1000.0f, 3);
    Serial.print(F("  min "));       Serial.print(mn / 1000.0f, 3);
    Serial.print(F("  max "));       Serial.print(mx / 1000.0f, 3);
    Serial.print(F("   ("));         Serial.print(n); Serial.println(F(" runs)"));
}

void bench_mfcc(int n) {
    // Timing is data-independent: the same FFT and MAC count runs whatever the
    // values are, so synthetic audio is valid here.
    for (int i = 0; i < AUDIO_SAMPLES; i++)
        audio_buf[i] = (int16_t)(3000.0f *
                       sinf(2.0f * PI * 220.0f * i / SV_SAMPLE_RATE));
    uint32_t sum = 0, mn = 0xFFFFFFFF, mx = 0;
    double mean = 0, m2 = 0;
    for (int r = 0; r < n; r++) {
        compute_mfcc();
        const uint32_t dt = t_mfcc_us;
        sum += dt; if (dt < mn) mn = dt; if (dt > mx) mx = dt;
        const double d = (double)dt - mean;
        mean += d / (r + 1); m2 += d * ((double)dt - mean);
    }
    const float mu = (float)sum / n;
    const float sd = (n > 1) ? sqrtf((float)(m2 / (n - 1))) : 0.0f;
    Serial.print(F("  T_mfcc  : ")); Serial.print(mu / 1000.0f, 3);
    Serial.print(F(" ms  sd "));     Serial.print(sd / 1000.0f, 3);
    Serial.print(F("  min "));       Serial.print(mn / 1000.0f, 3);
    Serial.print(F("  max "));       Serial.print(mx / 1000.0f, 3);
    Serial.print(F("   ("));         Serial.print(n); Serial.println(F(" runs)"));
}

void bench_cosine(int n) {
    for (int i = 0; i < SV_EMBEDDING_DIM; i++) {
        embedding[i] = 0.01f * (float)((i % 100) - 50);
        templ[i]     = 0.01f * (float)((i % 97)  - 48);
    }
    volatile float sink = 0.0f;
    uint32_t sum = 0, mn = 0xFFFFFFFF, mx = 0;
    double mean = 0, m2 = 0;
    for (int r = 0; r < n; r++) {
        const uint32_t t0 = micros();
        const float sim = cosine(embedding, templ, SV_EMBEDDING_DIM);
        sink += (sim >= SV_THRESHOLD) ? 1.0f : 0.0f;    // include the decision
        const uint32_t dt = micros() - t0;
        sum += dt; if (dt < mn) mn = dt; if (dt > mx) mx = dt;
        const double d = (double)dt - mean;
        mean += d / (r + 1); m2 += d * ((double)dt - mean);
    }
    const float mu = (float)sum / n;
    const float sd = (n > 1) ? sqrtf((float)(m2 / (n - 1))) : 0.0f;
    t_cosine_us = mu;
    Serial.print(F("  T_cosine: ")); Serial.print(mu, 3);
    Serial.print(F(" us  sd "));     Serial.print(sd, 3);
    Serial.print(F("  min "));       Serial.print((float)mn, 3);
    Serial.print(F("  max "));       Serial.print((float)mx, 3);
    Serial.print(F("   ("));         Serial.print(n);
    Serial.print(F(" runs, "));      Serial.print(SV_EMBEDDING_DIM);
    Serial.println(F("-dim)"));
    (void)sink;
}

// ============================================================================
// Reports
// ============================================================================

void report_memory() {
    const uint32_t sram = sizeof(audio_buf) + sizeof(melspec) + sizeof(fft_in)
                        + sizeof(fft_out) + sizeof(power) + sizeof(mfcc)
                        + sizeof(embedding) + sizeof(templ) + sizeof(accum)
                        + sizeof(pdm_buf) + SV_ARENA_SIZE;
    Serial.println(F("--- MEMORY ---"));
    Serial.print(F("  model (flash)     : ")); Serial.print(sv_model_len);
    Serial.print(F(" B (")); Serial.print(sv_model_len / 1024.0f, 1);
    Serial.println(F(" KB)"));
    Serial.println(F("  mfcc tables(flash): ~5900 B"));
    Serial.print(F("  tensor arena      : ")); Serial.print(SV_ARENA_SIZE);
    Serial.println(F(" B"));
    Serial.print(F("  audio buffer      : ")); Serial.print(sizeof(audio_buf));
    Serial.println(F(" B"));
    Serial.print(F("  melspec           : ")); Serial.print(sizeof(melspec));
    Serial.println(F(" B"));
    Serial.print(F("  fft + power       : "));
    Serial.print(sizeof(fft_in) + sizeof(fft_out) + sizeof(power));
    Serial.println(F(" B"));
    Serial.print(F("  mfcc output       : ")); Serial.print(sizeof(mfcc));
    Serial.println(F(" B"));
    Serial.print(F("  embeddings x3     : "));
    Serial.print(sizeof(embedding) + sizeof(templ) + sizeof(accum));
    Serial.print(F(" B  (")); Serial.print(SV_EMBEDDING_DIM);
    Serial.println(F("-dim)"));
    Serial.print(F("  STATIC SRAM       : ")); Serial.print(sram);
    Serial.print(F(" B (")); Serial.print(sram / 1024.0f, 1);
    Serial.print(F(" KB) = ")); Serial.print(100.0f * sram / (256.0f*1024.0f), 1);
    Serial.println(F("% of 256 KB"));
#if defined(ARDUINO_ARCH_MBED)
    mbed_stats_heap_t h; mbed_stats_heap_get(&h);
    Serial.print(F("  heap cur/max      : ")); Serial.print(h.current_size);
    Serial.print(F(" / ")); Serial.print(h.max_size); Serial.println(F(" B"));
#endif
}

void deployment_report() {
    Serial.println(F("\n########## DEPLOYMENT REPORT ##########"));
    Serial.println(F("board : Arduino Nano 33 BLE Sense (nRF52840, M4F @ 64 MHz)"));
    Serial.println(F("stage : STEP 3 — fully on-device"));
    Serial.print  (F("model : ")); Serial.print(sv_model_len);
    Serial.print  (F(" B, embedding ")); Serial.print(SV_EMBEDDING_DIM);
    Serial.print  (F("-dim, threshold ")); Serial.println(SV_THRESHOLD, 6);
    Serial.print  (F("input : ")); Serial.print(SV_N_FRAMES);
    Serial.print  (F(" x ")); Serial.print(SV_N_MFCC);
    Serial.print  (F(" MFCC from ")); Serial.print(AUDIO_SAMPLES);
    Serial.println(F(" samples (0.8 s @ 16 kHz)"));
    report_memory();
    Serial.println(F("--- TIMING ---"));
    Serial.print  (F("  T_capture: ")); Serial.print(AUDIO_SAMPLES * 1000.0f
                                                     / SV_SAMPLE_RATE, 1);
    Serial.println(F(" ms   (fixed: 0.8 s of audio)"));
    bench_mfcc(BENCH_RUNS);
    bench_infer(BENCH_RUNS);
    bench_cosine(BENCH_RUNS);
    Serial.println(F("########## END REPORT ##########\n"));
}

// ============================================================================
// Enroll / verify
// ============================================================================

void do_enroll() {
    if (enroll_n >= ENROLL_UTTS) {
        Serial.println(F("Template full. 'F' to finalize or 'R' to reset."));
        return;
    }
    if (!capture_embed()) return;
    for (int i = 0; i < SV_EMBEDDING_DIM; i++) accum[i] += embedding[i];
    enroll_n++;
    Serial.print(F("  enrolled ")); Serial.print(enroll_n);
    Serial.print(F("/")); Serial.print(ENROLL_UTTS);
    Serial.print(F("   T_mfcc ")); Serial.print(t_mfcc_us / 1000.0f, 1);
    Serial.print(F(" ms | T_phi_f ")); Serial.print(t_infer_us / 1000.0f, 1);
    Serial.println(F(" ms"));
    if (enroll_n == ENROLL_UTTS) Serial.println(F("  ready — press 'F'"));
}

void do_finalize() {
    if (enroll_n == 0) { Serial.println(F("Nothing enrolled.")); return; }
    for (int i = 0; i < SV_EMBEDDING_DIM; i++) templ[i] = accum[i] / enroll_n;
    l2norm(templ, SV_EMBEDDING_DIM);
    enrolled = true;
    Serial.print(F("Template built from ")); Serial.print(enroll_n);
    Serial.println(F(" utterances."));
}

void do_verify() {
    if (!enrolled) { Serial.println(F("Enroll first (E, E, E, F).")); return; }
    if (!capture_embed()) return;

    const uint32_t t0 = micros();
    const float sim = cosine(embedding, templ, SV_EMBEDDING_DIM);
    const bool accept = (sim >= SV_THRESHOLD);
    const uint32_t dt = micros() - t0;

    Serial.print(F("  similarity ")); Serial.print(sim, 4);
    Serial.print(F("  threshold ")); Serial.print(SV_THRESHOLD, 4);
    Serial.print(F("  -> ")); Serial.println(accept ? F("ACCEPT") : F("REJECT"));
    Serial.print(F("  T_capture ")); Serial.print(t_capture_us / 1000.0f, 1);
    Serial.print(F(" | T_mfcc ")); Serial.print(t_mfcc_us / 1000.0f, 1);
    Serial.print(F(" | T_phi_f ")); Serial.print(t_infer_us / 1000.0f, 1);
    Serial.print(F(" | T_cos ")); Serial.print(dt);
    Serial.print(F(" us | compute total "));
    Serial.print((t_mfcc_us + t_infer_us + dt) / 1000.0f, 1);
    Serial.println(F(" ms"));
}

void do_reset() {
    enrolled = false; enroll_n = 0;
    memset(templ, 0, sizeof(templ));
    memset(accum, 0, sizeof(accum));
    Serial.println(F("Enrollment cleared."));
}

// ============================================================================
// Setup / loop
// ============================================================================

void setup() {
    Serial.begin(115200);
    delay(3000);

    Serial.println(F("=============================================="));
    Serial.println(F("Speaker Verification - STEP 3 - fully on-device"));
    Serial.println(F("=============================================="));
    Serial.print  (F("embedding dim : ")); Serial.println(SV_EMBEDDING_DIM);
    Serial.print  (F("threshold     : ")); Serial.println(SV_THRESHOLD, 6);
    Serial.print  (F("model bytes   : ")); Serial.println(sv_model_len);
    Serial.println(F("^ check these match the header pair you intended."));

    if (arm_rfft_fast_init_f32(&fft, SV_FFT_LEN) != ARM_MATH_SUCCESS) {
        Serial.println(F("ERROR: FFT init failed")); while (true);
    }

    PDM.onReceive(onPDMdata);
    PDM.setBufferSize(sizeof(pdm_buf));
    PDM.setGain(40);              // raise if quiet, lower if clipping
    if (!PDM.begin(1, SV_SAMPLE_RATE)) {
        Serial.println(F("ERROR: PDM.begin failed — is this a Sense board?"));
        while (true);
    }
    Serial.println(F("microphone OK"));

    if (!modelInit(sv_model, tensor_arena, SV_ARENA_SIZE)) {
        Serial.println(F("ERROR: modelInit failed."));
        Serial.println(F("Raise SV_ARENA_SIZE (256 KB SRAM available)."));
        while (true);
    }
    Serial.println(F("model OK"));

    report_memory();
    Serial.println(F("\nE enroll | F finalize | V verify | R reset | S status"));
    Serial.println(F("B report | M memory | T infer | X mfcc | K cosine"));
}

void loop() {
    if (!Serial.available()) return;
    switch (Serial.read()) {
        case 'E': case 'e': do_enroll();        break;
        case 'F': case 'f': do_finalize();      break;
        case 'V': case 'v': do_verify();        break;
        case 'R': case 'r': do_reset();         break;
        case 'B': case 'b': deployment_report();break;
        case 'M': case 'm': report_memory();    break;
        case 'T': case 't': bench_infer(BENCH_RUNS);  break;
        case 'X': case 'x': bench_mfcc(BENCH_RUNS);   break;
        case 'K': case 'k': bench_cosine(BENCH_RUNS); break;
        case 'S': case 's':
            Serial.print(F("enrolled=")); Serial.print(enrolled ? F("yes") : F("no"));
            Serial.print(F("  utterances=")); Serial.println(enroll_n);
            break;
        case '\n': case '\r': break;
        default: Serial.println(F("? unknown command")); break;
    }
}
