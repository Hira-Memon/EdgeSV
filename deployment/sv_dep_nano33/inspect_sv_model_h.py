#!/usr/bin/env python3
"""
inspect_sv_model_h.py
------------------------------------------------------------------
Read a sv_model.h back into bytes and report which quantization
scheme it actually uses — and therefore whether TFLite Micro will
run it.

WHY
---
Two headers exist with different provenance:

  sv_model.h  32,368 B  guard TINY_DVECTOR_MODEL_H, const uint8_t,
                        hand-written comments  -> ran on the Nicla
  sv_model.h  28,904 B  guard SV_MODEL_H, const unsigned char,
                        "Auto-generated from ..."  -> produced by
                        make_sv_model_h.py, which only converts
                        *_dynamic.tflite (i.e. hybrid)

The "(INT8 hybrid)" note in the first file is a typed comment, not a
property of the bytes. This script reads the bytes and settles it.

TFLite Micro accepts: float32, float16, full-integer INT8.
TFLite Micro REJECTS: hybrid / dynamic-range (float32 activations
with int8 weights) — the error is

    Hybrid models are not supported on TFLite Micro.

    python inspect_sv_model_h.py sv_model.h [more.h ...]
------------------------------------------------------------------
"""
import re
import sys

import numpy as np
import tensorflow as tf


def header_to_bytes(path):
    """Extract the hex byte array from a sv_model.h."""
    src = open(path, "r", errors="ignore").read()
    m = re.search(r"sv_model\s*\[\s*\]\s*=\s*\{(.*?)\}\s*;", src, re.S)
    if not m:
        raise ValueError(f"{path}: could not find the sv_model[] array")
    hexes = re.findall(r"0x([0-9a-fA-F]{2})", m.group(1))
    return bytes(int(h, 16) for h in hexes)


def classify(path):
    blob = header_to_bytes(path)
    print("=" * 66)
    print(path)
    print("=" * 66)
    print(f"  bytes in array : {len(blob):,}")

    declared = re.search(r"sv_model_len\s*=\s*(\d+)", open(path, errors="ignore").read())
    if declared:
        d = int(declared.group(1))
        print(f"  sv_model_len   : {d:,}"
              + ("" if d == len(blob) else "   <-- MISMATCH with array length"))

    try:
        interp = tf.lite.Interpreter(model_content=blob)
        interp.allocate_tensors()
    except Exception as e:
        print(f"  FAILED to load: {type(e).__name__}: {e}")
        return

    d_in = interp.get_input_details()[0]
    d_out = interp.get_output_details()[0]
    print(f"  input          : {d_in['shape']} {d_in['dtype'].__name__}")
    print(f"  output         : {d_out['shape']} {d_out['dtype'].__name__}")

    dtypes = {}
    for t in interp.get_tensor_details():
        dtypes[t["dtype"].__name__] = dtypes.get(t["dtype"].__name__, 0) + 1
    print(f"  tensor dtypes  : {dtypes}")

    has_int8 = dtypes.get("int8", 0) > 0
    has_f32 = dtypes.get("float32", 0) > 0
    has_f16 = dtypes.get("float16", 0) > 0

    # Does any *activation* tensor carry quantization parameters? In a
    # full-integer model they do; in a hybrid model only the weights do.
    quantized_activations = 0
    for t in interp.get_tensor_details():
        scale = t["quantization_parameters"]["scales"]
        if len(scale) and t["dtype"].__name__ == "int8":
            # weights are usually 3-4D, activations 2-3D with a batch dim
            if len(t["shape"]) and t["shape"][0] == 1:
                quantized_activations += 1

    if has_f16:
        verdict, tflm = "float16 quantization", "SUPPORTED"
    elif not has_int8:
        verdict, tflm = "plain float32 (no quantization)", "SUPPORTED"
    elif has_int8 and quantized_activations > 0:
        verdict, tflm = "full-integer INT8", "SUPPORTED"
    elif has_int8 and has_f32:
        verdict, tflm = ("hybrid / dynamic-range INT8 "
                         "(int8 weights, float32 activations)"), "REJECTED"
    else:
        verdict, tflm = "int8, scheme unclear", "check manually"

    print(f"\n  QUANTIZATION   : {verdict}")
    print(f"  TFLite Micro   : {tflm}")
    if tflm == "REJECTED":
        print("  -> This is the file producing "
              "'Hybrid models are not supported'.")
    print()


if __name__ == "__main__":
    paths = sys.argv[1:] or ["sv_model.h"]
    for p in paths:
        try:
            classify(p)
        except Exception as e:
            print(f"{p}: {type(e).__name__}: {e}\n")
