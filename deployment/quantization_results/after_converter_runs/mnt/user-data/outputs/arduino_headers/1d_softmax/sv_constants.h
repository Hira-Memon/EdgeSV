#ifndef SV_CONSTANTS_H
#define SV_CONSTANTS_H

// ============================================================
// Model: 1D CNN + Softmax   (dvector_1d_softmax_dynamic.tflite)
// Same architecture/footprint as 1D+ArcFace, so it also runs on-device.
// Input : 80 frames x 13 MFCC  (fed flat, 1040 floats)
// Output: 64-dim embedding (raw; the .ino L2-normalizes it)
// ============================================================

#define SV_N_FRAMES       80
#define SV_N_MFCC         13
#define SV_EMBEDDING_DIM  64

// Cosine-similarity accept threshold. TUNE ON-DEVICE.
//   n=1 (val tau): 0.5289   <-- default
//   n=8 (val tau): 0.7346
#define SV_THRESHOLD      0.5289f

#endif  // SV_CONSTANTS_H
