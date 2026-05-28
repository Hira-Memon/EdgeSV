// Speaker Verification constants for MCU
// Trained on LibriSpeech (200 speakers) with ArcFace
// EER: 14.00%

#ifndef SV_CONSTANTS_H
#define SV_CONSTANTS_H

#define SV_SAMPLE_RATE    16000
#define SV_N_MFCC         13
#define SV_N_FRAMES       80
#define SV_N_FFT          400
#define SV_HOP_LENGTH     160
#define SV_N_MELS         40
#define SV_EMBEDDING_DIM  64

// Verification threshold
#define SV_THRESHOLD      0.301011f

// Input/output types: float32 (hybrid quantization)
// L2-normalize embeddings on MCU before cosine similarity

const float sv_mfcc_mean[13] = {
  -225.691025f, 54.012989f, 5.561700f, 18.542576f, 1.352462f, 2.258013f, -1.936643f, -1.238586f, -0.136781f, -0.735984f, -0.581779f, -0.700054f, 0.279575f
};

const float sv_mfcc_std[13] = {
  78.385002f, 41.852871f, 21.372351f, 18.544441f, 14.913696f, 11.755441f, 10.783497f, 9.909801f, 8.541470f, 7.969756f, 6.994083f, 7.104072f, 6.309667f
};

#endif // SV_CONSTANTS_H
