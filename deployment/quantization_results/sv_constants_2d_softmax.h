#ifndef SV_CONSTANTS_H
#define SV_CONSTANTS_H

// ============================================================
// Model: 2D / TinySV CNN + Softmax   (dvector_2d_softmax_dynamic.tflite)
// WARNING: does NOT fit on the nRF52832 (64 KB RAM). Same caveat as the 2D
// ArcFace variant. Provided for completeness / desktop TFLite use only.
// Input : 80 frames x 13 MFCC x 1  (fed flat, 1040 floats -> same count)
// Output: 448-dim embedding (raw; the .ino L2-normalizes it)
// ============================================================

#define SV_N_FRAMES       80
#define SV_N_MFCC         13
#define SV_EMBEDDING_DIM  448

// Cosine-similarity accept threshold. TUNE ON-DEVICE (if you ever fit it).
//   n=1 (val tau): 0.3019   <-- default
//   n=8 (val tau): 0.4396
#define SV_THRESHOLD      0.3019f

#endif  // SV_CONSTANTS_H
