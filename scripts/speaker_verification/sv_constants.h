// Speaker Verification constants for MCU
// Trained on LibriSpeech (200 speakers) with ArcFace
// EER: 8.64%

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
#define SV_THRESHOLD      0.283823f

// Input/output types: float32 (hybrid quantization)
// L2-normalize embeddings on MCU before cosine similarity

const float sv_mfcc_mean[13] = {
  -227.217819f, 53.734989f, 5.162707f, 19.030704f, 1.191424f, 2.294849f, -2.140976f, -1.425549f, 0.262925f, -0.462845f, -0.797954f, -0.527156f, 0.064623f
};

const float sv_mfcc_std[13] = {
  80.086189f, 42.385296f, 21.169357f, 18.887819f, 14.837342f, 11.377822f, 10.921203f, 9.850004f, 8.587707f, 8.024467f, 6.915921f, 6.969267f, 6.404051f
};

#endif // SV_CONSTANTS_H
