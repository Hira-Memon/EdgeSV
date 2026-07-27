#ifndef SV_CONSTANTS_H
#define SV_CONSTANTS_H

// ============================================================
// Model: 1D CNN + ArcFace   (dvector_1d_arcface_dynamic.tflite)
// This is the model that actually fits and runs on the Nicla Voice.
// Input : 80 frames x 13 MFCC  (fed flat, 1040 floats)
// Output: 64-dim embedding (raw; the .ino L2-normalizes it)
// ============================================================

#define SV_N_FRAMES       80
#define SV_N_MFCC         13
#define SV_EMBEDDING_DIM  64

// Cosine-similarity accept threshold.
// Default below is the validation-derived EER tau at n=1 enrollment utterance.
// TUNE THIS ON-DEVICE for your enrollment count (MAX_ENROLL_UTTS=5 averages up
// to 5 utts, so the operating point sits between the n=1 and n=8 values).
//   n=1 (val tau): 0.3660   <-- default
//   n=8 (val tau): 0.5818
//   earlier empirical on-device value seen in notes: ~0.28
#define SV_THRESHOLD      0.3660f

#endif  // SV_CONSTANTS_H
