#!/usr/bin/env python3
"""
make_mfcc_tables.py
------------------------------------------------------------------
Emit sv_mfcc_tables.h: the Hann window, mel filterbank and DCT-II
matrix needed to compute MFCCs on the Nano 33 BLE Sense.

WHY GENERATE THESE INSTEAD OF WRITING THEM IN C
-----------------------------------------------
The model was trained on librosa's MFCCs. librosa has specific
conventions that a hand-written C front end almost never reproduces:

  * Slaney mel scale (htk=False), NOT the HTK formula most embedded
    examples use
  * Slaney area normalisation of the filters (norm='slaney')
  * power spectrum (power=2.0), not magnitude
  * power_to_db with ref=1.0, amin=1e-10, top_db=80
  * orthonormal DCT-II (norm='ortho')

Get any of these wrong and the model still runs, still emits a
64-dim vector, and the vector is simply wrong — so verification
fails in a way that looks like a model bug. Generating the tables
from librosa itself removes the whole class of error.

THE ONE UNAVOIDABLE DEVIATION
-----------------------------
Training uses n_fft=400. CMSIS-DSP's arm_rfft_fast_f32 only accepts
powers of two, and a 400-point DFT by other means is far too slow on
a 64 MHz M4. So each 400-sample Hann-windowed frame is zero-padded to
512 and transformed with a 512-point FFT.

Zero-padding does not change the underlying spectrum; it samples it
more finely (31.25 Hz bins instead of 40 Hz). Because mel filters are
wide triangular integrators, the resulting mel energies are close but
not identical. The filterbank below is therefore built for n_fft=512
so the binning is at least self-consistent.

This is a real deviation and belongs in the paper's methods.
Verify its size with the 'C' command in the sketch, which dumps the
device's MFCCs for diffing against librosa.

    pip install librosa numpy
    python make_mfcc_tables.py > sv_mfcc_tables.h
------------------------------------------------------------------
"""
import sys

import numpy as np
import librosa

SR       = 16000
N_FFT    = 400      # librosa's value — the window length
N_FFT_HW = 512      # what the device actually transforms (zero-padded)
HOP      = 160
N_MELS   = 40
N_MFCC   = 13
N_FRAMES = 80


def c_array(name, arr, per_line=8, fmt="%.8ef"):
    out = [f"const float {name}[{len(arr)}] = {{"]
    line = "  "
    for i, v in enumerate(arr):
        line += (fmt % v)
        if i < len(arr) - 1:
            line += ", "
        if (i + 1) % per_line == 0:
            out.append(line)
            line = "  "
    if line.strip():
        out.append(line)
    out.append("};")
    return "\n".join(out)


def main():
    # --- Hann window, 400 samples, matching librosa's sym=False ------------
    window = librosa.filters.get_window("hann", N_FFT, fftbins=True)

    # --- Mel filterbank, built by librosa itself ---------------------------
    # Slaney scale + Slaney normalisation, exactly as
    # librosa.feature.melspectrogram uses by default.
    mel_fb = librosa.filters.mel(sr=SR, n_fft=N_FFT_HW, n_mels=N_MELS,
                                 htk=False, norm="slaney")   # (40, 257)
    n_bins = mel_fb.shape[1]

    # Store sparsely: each mel filter is nonzero over a short contiguous run
    # of bins. Dense would be 40*257*4 = 41 KB; sparse is about 2 KB.
    starts, stops, weights = [], [], []
    for m in range(N_MELS):
        nz = np.nonzero(mel_fb[m])[0]
        if len(nz) == 0:
            starts.append(0); stops.append(0)
            continue
        s, e = int(nz[0]), int(nz[-1]) + 1
        starts.append(s); stops.append(e)
        weights.extend(mel_fb[m, s:e].tolist())

    offsets = [0]
    for m in range(N_MELS):
        offsets.append(offsets[-1] + (stops[m] - starts[m]))

    # --- Orthonormal DCT-II matrix, 13 x 40 --------------------------------
    # MFCC = dct(log_mel, type=2, norm='ortho')[:13]
    dct = np.zeros((N_MFCC, N_MELS), dtype=np.float64)
    for k in range(N_MFCC):
        for n in range(N_MELS):
            dct[k, n] = np.cos(np.pi * k * (2 * n + 1) / (2 * N_MELS))
    dct[0, :] *= np.sqrt(1.0 / N_MELS)
    dct[1:, :] *= np.sqrt(2.0 / N_MELS)

    # sanity check against scipy, so a silent convention slip is caught here
    try:
        from scipy.fftpack import dct as sdct
        probe = np.random.RandomState(0).randn(N_MELS)
        ref = sdct(probe, type=2, norm="ortho")[:N_MFCC]
        got = dct @ probe
        err = float(np.abs(ref - got).max())
        assert err < 1e-9, f"DCT matrix mismatch: {err}"
        print(f"// DCT matrix verified against scipy (max err {err:.2e})",
              file=sys.stderr)
    except ImportError:
        print("// scipy not available; DCT matrix not cross-checked",
              file=sys.stderr)

    bytes_total = (len(window) + len(weights) + N_MFCC * N_MELS) * 4 \
        + (N_MELS * 2 + N_MELS + 1) * 2
    print(f"// tables ~{bytes_total} B ({bytes_total/1024:.1f} KB)",
          file=sys.stderr)

    # --- emit --------------------------------------------------------------
    w = sys.stdout.write
    w("// Auto-generated by make_mfcc_tables.py — DO NOT EDIT\n")
    w("// Tables taken directly from librosa so the on-device front end\n")
    w("// matches the training front end's conventions.\n")
    w("#ifndef SV_MFCC_TABLES_H\n#define SV_MFCC_TABLES_H\n\n")

    w(f"#define SV_FFT_LEN      {N_FFT_HW}   // zero-padded from {N_FFT}\n")
    w(f"#define SV_WIN_LEN      {N_FFT}\n")
    w(f"#define SV_N_BINS       {n_bins}\n")
    w(f"#define SV_MEL_NNZ      {len(weights)}\n")
    w("#define SV_LOG_AMIN     1.0e-10f\n")
    w("#define SV_TOP_DB       80.0f\n\n")

    w("// Hann window (periodic), applied to the 400-sample frame\n")
    w(c_array("sv_hann", window)); w("\n\n")

    w("// Mel filterbank, sparse CSR-style over FFT bins\n")
    w(f"const uint16_t sv_mel_start[{N_MELS}] = {{"
      + ", ".join(str(s) for s in starts) + "};\n")
    w(f"const uint16_t sv_mel_stop[{N_MELS}] = {{"
      + ", ".join(str(s) for s in stops) + "};\n")
    w(f"const uint16_t sv_mel_offset[{N_MELS + 1}] = {{"
      + ", ".join(str(o) for o in offsets) + "};\n")
    w(c_array("sv_mel_weights", weights)); w("\n\n")

    w("// Orthonormal DCT-II, row-major [13][40]\n")
    w(c_array("sv_dct", dct.flatten())); w("\n\n")

    w("#endif  // SV_MFCC_TABLES_H\n")


if __name__ == "__main__":
    main()
