#!/usr/bin/env python3
"""
make_headers.py
------------------------------------------------------------------
Emit the complete, matched header set for a Nano 33 BLE Sense build:

    sv_model.h        the .tflite as a C byte array
    sv_constants.h    front-end dims, MFCC mean/std, decision threshold
    sv_mfcc_tables.h  Hann window, mel filterbank, DCT-II matrix

All three carry the SAME SV_BUILD_ID. The sketch static_asserts that
they agree, so a mismatched set fails at COMPILE time instead of
running happily and producing meaningless similarity scores.

WHY THIS EXISTS
---------------
These three files describe one trained model: the weights, the
normalisation its input expects, and the tables that produce that
input. Nothing used to connect them. Pairing a model with another
run's constants compiles, boots and runs -- it just returns garbage,
silently. That is how three different (mean, std) pairs and two
different model lineages ended up in the tree, all named sv_model.h /
sv_constants.h.

Model dimensions are read FROM THE .tflite, not typed in, so the
frames/coefficients the sketch assumes are checked against what the
network actually accepts.

INPUTS -- all already produced by scripts/comparative_study_refactored/
sv_driver.ipynb; nothing new to save:

    --tflite       the converted model
    --norm-stats   mfcc_norm_stats.npz   (keys: mean, std)
    --tau-csv      table4_valtau.csv     (column 'tau', row --tau-n)
    --eer-csv      table4_eer.csv        (optional, provenance comment)

USAGE (in Colab, with Drive mounted)

    python make_headers.py \
        --tflite     /content/drive/MyDrive/thesis_cache/dvector_1d_arcface_dyn.tflite \
        --norm-stats /content/drive/MyDrive/thesis_cache/mfcc_norm_stats.npz \
        --tau-csv    /content/drive/MyDrive/thesis_cache/table4_valtau.csv \
        --eer-csv    /content/drive/MyDrive/thesis_cache/table4_eer.csv \
        --tau-n 1 \
        --out-dir    speaker_verification_nano33_step2

Front-end geometry defaults to the published 80 x 13 configuration.
Override for the MFCC sweep: --n-frames 160 --n-mfcc 20 etc.
------------------------------------------------------------------
"""
import argparse
import datetime
import hashlib
import json
import os
import struct
import sys

import numpy as np


# ============================================================================
# Model inspection
# ============================================================================

def load_tflite(path):
    with open(path, "rb") as f:
        return f.read()


def describe_model(payload):
    """Read input/output geometry and quantization scheme from the model.

    Returns a dict. Requires tensorflow; without it the geometry must be
    supplied by hand, which is exactly the failure mode this script exists
    to remove -- so we fail loudly instead of guessing.
    """
    try:
        import tensorflow as tf
    except ImportError:
        sys.exit("ERROR: tensorflow is required to read the model geometry.\n"
                 "       Run this where the .tflite was produced (Colab).")

    interp = tf.lite.Interpreter(model_content=payload)
    interp.allocate_tensors()
    d_in = interp.get_input_details()[0]
    d_out = interp.get_output_details()[0]

    shape = list(d_in["shape"])
    if len(shape) < 3:
        sys.exit(f"ERROR: unexpected input rank {len(shape)} (shape {shape}).")
    frames, coeffs = int(shape[1]), int(shape[2])
    emb_dim = int(list(d_out["shape"])[-1])

    dtypes = {}
    for t in interp.get_tensor_details():
        n = t["dtype"].__name__
        dtypes[n] = dtypes.get(n, 0) + 1

    has_int8 = dtypes.get("int8", 0) > 0
    has_f32 = dtypes.get("float32", 0) > 0
    has_f16 = dtypes.get("float16", 0) > 0

    # In a full-integer model the activation tensors carry quantization
    # parameters too; in a hybrid model only the weights do.
    quantized_activations = sum(
        1 for t in interp.get_tensor_details()
        if t["dtype"].__name__ == "int8"
        and len(t["quantization_parameters"]["scales"])
        and len(t["shape"]) and t["shape"][0] == 1)

    if has_f16:
        scheme, tflm_ok = "float16", True
    elif not has_int8:
        scheme, tflm_ok = "float32", True
    elif quantized_activations > 0:
        scheme, tflm_ok = "full-integer INT8", True
    elif has_f32:
        scheme, tflm_ok = "hybrid / dynamic-range INT8", False
    else:
        scheme, tflm_ok = "INT8 (scheme unclear)", False

    return dict(frames=frames, coeffs=coeffs, emb_dim=emb_dim,
                in_dtype=d_in["dtype"].__name__,
                out_dtype=d_out["dtype"].__name__,
                scheme=scheme, tflm_ok=tflm_ok, input_shape=shape)


# ============================================================================
# Run metadata
# ============================================================================

def read_norm_stats(path, n_mfcc):
    z = np.load(path)
    mean, std = np.asarray(z["mean"], float), np.asarray(z["std"], float)
    if len(mean) < n_mfcc or len(std) < n_mfcc:
        sys.exit(f"ERROR: {path} holds {len(mean)} coefficients, "
                 f"but --n-mfcc is {n_mfcc}.")
    # The sweep slices coefficients by DCT truncation, so the first n_mfcc
    # stats are exactly the stats of the truncated front end.
    return mean[:n_mfcc], std[:n_mfcc]


def read_tau(path, n):
    import pandas as pd
    df = pd.read_csv(path)
    if "tau" not in df.columns:
        sys.exit(f"ERROR: {path} has no 'tau' column. Produce it with "
                 f"evaluate_full_table4(..., threshold_mode='global_tau').")
    row = df[df["n"] == n]
    if row.empty:
        sys.exit(f"ERROR: {path} has no row for n={n} (has {list(df['n'])}).")
    tau = float(row["tau"].iloc[0])
    if not np.isfinite(tau):
        sys.exit(f"ERROR: tau for n={n} is {tau} -- validation could not "
                 f"support {n} enrollment utterances. Pick another --tau-n.")
    src = str(row["tau_source"].iloc[0]) if "tau_source" in row else "unknown"
    return tau, src


def read_eer(path, n):
    if not path or not os.path.exists(path):
        return None
    import pandas as pd
    df = pd.read_csv(path)
    row = df[df["n"] == n]
    if row.empty or "eer" not in df.columns:
        return None
    return float(row["eer"].iloc[0])


# ============================================================================
# Build id -- the fingerprint shared by all three headers
# ============================================================================

def compute_build_id(payload, geometry, mean, std, threshold):
    h = hashlib.sha256()
    h.update(payload)
    h.update(json.dumps(geometry, sort_keys=True).encode())
    h.update(np.asarray(mean, dtype=np.float64).tobytes())
    h.update(np.asarray(std, dtype=np.float64).tobytes())
    h.update(struct.pack("<d", threshold))
    digest = h.hexdigest()
    return digest[:8], digest


# ============================================================================
# MFCC tables (librosa-derived; ported from make_mfcc_tables.py)
# ============================================================================

def build_mfcc_tables(sr, n_fft, n_fft_hw, n_mels, n_mfcc):
    try:
        import librosa
    except ImportError:
        sys.exit("ERROR: librosa is required to build the MFCC tables.")

    window = librosa.filters.get_window("hann", n_fft, fftbins=True)
    mel_fb = librosa.filters.mel(sr=sr, n_fft=n_fft_hw, n_mels=n_mels,
                                 htk=False, norm="slaney")
    n_bins = mel_fb.shape[1]

    starts, stops, weights = [], [], []
    for m in range(n_mels):
        nz = np.nonzero(mel_fb[m])[0]
        if len(nz) == 0:
            starts.append(0); stops.append(0)
            continue
        s, e = int(nz[0]), int(nz[-1]) + 1
        starts.append(s); stops.append(e)
        weights.extend(mel_fb[m, s:e].tolist())

    offsets = [0]
    for m in range(n_mels):
        offsets.append(offsets[-1] + (stops[m] - starts[m]))

    dct = np.zeros((n_mfcc, n_mels), dtype=np.float64)
    for k in range(n_mfcc):
        for n in range(n_mels):
            dct[k, n] = np.cos(np.pi * k * (2 * n + 1) / (2 * n_mels))
    dct[0, :] *= np.sqrt(1.0 / n_mels)
    dct[1:, :] *= np.sqrt(2.0 / n_mels)

    try:
        from scipy.fftpack import dct as sdct
        probe = np.random.RandomState(0).randn(n_mels)
        err = float(np.abs(sdct(probe, type=2, norm="ortho")[:n_mfcc]
                           - dct @ probe).max())
        if err > 1e-9:
            sys.exit(f"ERROR: DCT matrix mismatch vs scipy ({err:.2e}).")
    except ImportError:
        print("  (scipy absent; DCT matrix not cross-checked)", file=sys.stderr)

    return dict(window=window, n_bins=n_bins, starts=starts, stops=stops,
                offsets=offsets, weights=weights, dct=dct)


# ============================================================================
# Emitters
# ============================================================================

def c_float_array(name, arr, per_line=8, fmt="%.8ef"):
    out = [f"const float {name}[{len(arr)}] = {{"]
    line = "  "
    for i, v in enumerate(arr):
        line += (fmt % v)
        if i < len(arr) - 1:
            line += ", "
        if (i + 1) % per_line == 0:
            out.append(line); line = "  "
    if line.strip():
        out.append(line)
    out.append("};")
    return "\n".join(out)


def provenance_block(meta):
    return "\n".join(f"// {line}" for line in [
        "GENERATED by make_headers.py -- DO NOT EDIT BY HAND.",
        "Edit the source run and regenerate; hand edits break SV_BUILD_ID.",
        "",
        f"build id     : 0x{meta['build_id']}",
        f"model sha256 : {meta['sha_full'][:32]}...",
        f"source       : {meta['tflite_name']}",
        f"quantization : {meta['scheme']}"
        + ("" if meta["tflm_ok"] else "   [TFLite Micro CANNOT run this]"),
        f"input        : {meta['frames']} frames x {meta['coeffs']} coeffs "
        f"({meta['in_dtype']} in, {meta['out_dtype']} out)",
        f"embedding    : {meta['emb_dim']}-d",
        f"threshold    : {meta['threshold']:.6f}  (from {meta['tau_source']}, "
        f"n={meta['tau_n']})",
        f"EER          : {meta['eer_str']}",
        f"generated    : {meta['timestamp']}",
    ])


def emit_model_h(path, payload, meta):
    with open(path, "w") as f:
        f.write(provenance_block(meta) + "\n\n")
        f.write("#ifndef SV_MODEL_H\n#define SV_MODEL_H\n\n")
        f.write(f"#define SV_BUILD_ID             0x{meta['build_id']}UL\n")
        f.write(f"#define SV_MODEL_INPUT_FRAMES   {meta['frames']}\n")
        f.write(f"#define SV_MODEL_INPUT_COEFFS   {meta['coeffs']}\n")
        f.write(f"#define SV_MODEL_EMBEDDING_DIM  {meta['emb_dim']}\n")
        f.write(f'#define SV_MODEL_QUANT          "{meta["scheme"]}"\n')
        f.write(f'#define SV_MODEL_SHA            "{meta["sha_full"][:16]}"\n\n')
        f.write("alignas(16) const unsigned char sv_model[] = {\n")
        for i, b in enumerate(payload):
            if i % 12 == 0:
                f.write("  ")
            f.write("0x%02x" % b)
            if i < len(payload) - 1:
                f.write(", ")
            if (i + 1) % 12 == 0:
                f.write("\n")
        f.write("\n};\n\n")
        f.write(f"const unsigned int sv_model_len = {len(payload)};\n\n")
        f.write("#endif  // SV_MODEL_H\n")


def emit_constants_h(path, meta, mean, std, args):
    with open(path, "w") as f:
        f.write(provenance_block(meta) + "\n\n")
        f.write("#ifndef SV_CONSTANTS_H\n#define SV_CONSTANTS_H\n\n")
        f.write(f"#define SV_CONSTANTS_BUILD_ID  0x{meta['build_id']}UL\n\n")
        f.write(f"#define SV_SAMPLE_RATE    {args.sr}\n")
        f.write(f"#define SV_N_MFCC         {meta['coeffs']}\n")
        f.write(f"#define SV_N_FRAMES       {meta['frames']}\n")
        f.write(f"#define SV_N_FFT          {args.n_fft}\n")
        f.write(f"#define SV_HOP_LENGTH     {args.hop}\n")
        f.write(f"#define SV_N_MELS         {args.n_mels}\n")
        f.write(f"#define SV_EMBEDDING_DIM  {meta['emb_dim']}\n\n")
        f.write("// Decision threshold, cosine similarity against the "
                "enrolled template.\n")
        f.write(f"#define SV_THRESHOLD      {meta['threshold']:.6f}f\n\n")
        f.write("// Per-coefficient standardisation, TRAIN statistics.\n")
        f.write("// The device applies (mfcc - mean) / std before inference.\n")
        f.write(c_float_array("sv_mfcc_mean", mean, per_line=7, fmt="%.6ff"))
        f.write("\n\n")
        f.write(c_float_array("sv_mfcc_std", std, per_line=7, fmt="%.6ff"))
        f.write("\n\n#endif  // SV_CONSTANTS_H\n")


def emit_tables_h(path, meta, tb, args):
    with open(path, "w") as f:
        f.write(provenance_block(meta) + "\n")
        f.write("// Tables come straight from librosa so the on-device front\n"
                "// end matches training: Slaney mel scale, Slaney filter\n"
                "// normalisation, power spectrum, orthonormal DCT-II.\n\n")
        f.write("#ifndef SV_MFCC_TABLES_H\n#define SV_MFCC_TABLES_H\n\n")
        f.write(f"#define SV_TABLES_BUILD_ID  0x{meta['build_id']}UL\n\n")
        f.write(f"#define SV_FFT_LEN      {args.fft_hw}   "
                f"// zero-padded from {args.n_fft}\n")
        f.write(f"#define SV_WIN_LEN      {args.n_fft}\n")
        f.write(f"#define SV_N_BINS       {tb['n_bins']}\n")
        f.write(f"#define SV_MEL_NNZ      {len(tb['weights'])}\n")
        f.write("#define SV_LOG_AMIN     1.0e-10f\n")
        f.write("#define SV_TOP_DB       80.0f\n\n")
        f.write("// Hann window (periodic)\n")
        f.write(c_float_array("sv_hann", tb["window"])); f.write("\n\n")
        f.write("// Mel filterbank, sparse CSR-style over FFT bins\n")
        n_mels = args.n_mels
        f.write(f"const uint16_t sv_mel_start[{n_mels}] = {{"
                + ", ".join(str(s) for s in tb["starts"]) + "};\n")
        f.write(f"const uint16_t sv_mel_stop[{n_mels}] = {{"
                + ", ".join(str(s) for s in tb["stops"]) + "};\n")
        f.write(f"const uint16_t sv_mel_offset[{n_mels + 1}] = {{"
                + ", ".join(str(o) for o in tb["offsets"]) + "};\n")
        f.write(c_float_array("sv_mel_weights", tb["weights"])); f.write("\n\n")
        f.write(f"// Orthonormal DCT-II, row-major [{meta['coeffs']}][{n_mels}]\n")
        f.write(c_float_array("sv_dct", tb["dct"].flatten())); f.write("\n\n")
        f.write("#endif  // SV_MFCC_TABLES_H\n")


# ============================================================================
# Main
# ============================================================================

def main():
    p = argparse.ArgumentParser(
        description="Emit a matched, build-id-stamped header set.")
    p.add_argument("--tflite", required=True)
    p.add_argument("--norm-stats", required=True,
                   help="mfcc_norm_stats.npz (keys: mean, std)")
    p.add_argument("--tau-csv", help="table4_valtau.csv (column 'tau')")
    p.add_argument("--threshold", type=float,
                   help="override the threshold instead of reading --tau-csv")
    p.add_argument("--tau-n", type=int, default=1,
                   help="which n's tau to deploy (default 1)")
    p.add_argument("--eer-csv", help="table4_eer.csv, for the comment block")
    p.add_argument("--out-dir", default=".")
    p.add_argument("--sr", type=int, default=16000)
    p.add_argument("--n-fft", type=int, default=400)
    p.add_argument("--fft-hw", type=int, default=512,
                   help="FFT length the device runs (power of two)")
    p.add_argument("--hop", type=int, default=160)
    p.add_argument("--n-mels", type=int, default=40)
    args = p.parse_args()

    payload = load_tflite(args.tflite)
    m = describe_model(payload)

    if m["coeffs"] > args.n_mels:
        sys.exit(f"ERROR: model wants {m['coeffs']} coefficients but only "
                 f"{args.n_mels} mel bands are configured.")

    mean, std = read_norm_stats(args.norm_stats, m["coeffs"])

    if args.threshold is not None:
        threshold, tau_source = args.threshold, "--threshold override"
    elif args.tau_csv:
        threshold, tau_source = read_tau(args.tau_csv, args.tau_n)
    else:
        sys.exit("ERROR: supply --tau-csv or --threshold.")

    eer = read_eer(args.eer_csv, args.tau_n)

    geometry = dict(frames=m["frames"], coeffs=m["coeffs"],
                    emb_dim=m["emb_dim"], sr=args.sr, n_fft=args.n_fft,
                    fft_hw=args.fft_hw, hop=args.hop, n_mels=args.n_mels)
    build_id, sha_full = compute_build_id(payload, geometry, mean, std,
                                          threshold)

    meta = dict(build_id=build_id, sha_full=sha_full,
                tflite_name=os.path.basename(args.tflite),
                scheme=m["scheme"], tflm_ok=m["tflm_ok"],
                frames=m["frames"], coeffs=m["coeffs"], emb_dim=m["emb_dim"],
                in_dtype=m["in_dtype"], out_dtype=m["out_dtype"],
                threshold=threshold, tau_source=tau_source, tau_n=args.tau_n,
                eer_str=(f"{eer:.2%} at n={args.tau_n}" if eer is not None
                         else "not supplied"),
                timestamp=datetime.datetime.now().isoformat(timespec="seconds"))

    tb = build_mfcc_tables(args.sr, args.n_fft, args.fft_hw, args.n_mels,
                           m["coeffs"])

    os.makedirs(args.out_dir, exist_ok=True)
    emit_model_h(os.path.join(args.out_dir, "sv_model.h"), payload, meta)
    emit_constants_h(os.path.join(args.out_dir, "sv_constants.h"), meta,
                     mean, std, args)
    emit_tables_h(os.path.join(args.out_dir, "sv_mfcc_tables.h"), meta, tb,
                  args)

    print(f"\nBuild id 0x{build_id}  ->  {args.out_dir}/")
    print(f"  sv_model.h        {len(payload):,} B model, "
          f"{m['frames']}x{m['coeffs']} in, {m['emb_dim']}-d out")
    print(f"  sv_constants.h    threshold {threshold:.6f} ({tau_source})")
    print(f"  sv_mfcc_tables.h  {args.n_fft}->{args.fft_hw} FFT, "
          f"{args.n_mels} mels, {m['coeffs']} DCT rows")
    print(f"  quantization      {m['scheme']}")
    if not m["tflm_ok"]:
        print("\n  WARNING: TFLite Micro cannot execute this quantization\n"
              "           scheme. It has no hybrid CONV_2D kernel, so the\n"
              "           sketch will fail at invoke with:\n"
              "             'Hybrid models are not supported on TFLite Micro.'\n"
              "           Headers were still written -- the set is internally\n"
              "           consistent, the model simply will not run as-is.")


if __name__ == "__main__":
    main()
