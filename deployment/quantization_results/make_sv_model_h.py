#!/usr/bin/env python3
"""
make_sv_model_h.py
------------------------------------------------------------------
Convert the dynamic-INT8 .tflite files into Arduino C headers named
exactly the way speaker_verification.ino expects: `sv_model` and
`sv_model_len`. This is your original tflite_to_c_header, fixed so the
symbol names match the sketch (the "missing link").

Run this in the environment where the .tflite files live (e.g. Colab
with Drive mounted). It writes one sv_model.h per model into its own
folder so the pairs stay together with the matching sv_constants.h.

    python make_sv_model_h.py            # uses BASE below
    python make_sv_model_h.py /path/to/thesis_cache
------------------------------------------------------------------
"""
import os
import sys

# Where your *_dynamic.tflite files live:
BASE = sys.argv[1] if len(sys.argv) > 1 else "/content/drive/MyDrive/thesis_cache"
OUT  = "arduino_headers"   # output folder (one subfolder per model)

# tflite filename  ->  output subfolder name
MODELS = {
    "dvector_1d_arcface_dynamic.tflite": "1d_arcface",
    "dvector_1d_softmax_dynamic.tflite": "1d_softmax",
    "dvector_2d_arcface_dynamic.tflite": "2d_arcface",
    "dvector_2d_softmax_dynamic.tflite": "2d_softmax",
}


def tflite_to_sv_model_h(tflite_path, header_path):
    """.tflite -> sv_model.h. Equivalent to: xxd -i model.tflite > sv_model.h
    but with the symbol names the sketch needs (sv_model / sv_model_len)."""
    with open(tflite_path, "rb") as f:
        model_bytes = f.read()

    with open(header_path, "w") as f:
        f.write("// Auto-generated from %s\n" % os.path.basename(tflite_path))
        f.write("// Model size: %d bytes (%.1f KB)\n" %
                (len(model_bytes), len(model_bytes) / 1024))
        f.write("#ifndef SV_MODEL_H\n#define SV_MODEL_H\n\n")
        f.write("alignas(16) const unsigned char sv_model[] = {\n")
        for i, b in enumerate(model_bytes):
            if i % 12 == 0:
                f.write("  ")
            f.write("0x%02x" % b)
            if i < len(model_bytes) - 1:
                f.write(", ")
            if (i + 1) % 12 == 0:
                f.write("\n")
        f.write("\n};\n\n")
        f.write("const unsigned int sv_model_len = %d;\n\n" % len(model_bytes))
        f.write("#endif  // SV_MODEL_H\n")
    return len(model_bytes)


def main():
    made = 0
    for tfl_name, subdir in MODELS.items():
        tfl_path = os.path.join(BASE, tfl_name)
        if not os.path.exists(tfl_path):
            print("  SKIP (not found): %s" % tfl_path)
            continue
        out_dir = os.path.join(OUT, subdir)
        os.makedirs(out_dir, exist_ok=True)
        n = tflite_to_sv_model_h(tfl_path, os.path.join(out_dir, "sv_model.h"))
        print("  OK  %-32s -> %s/sv_model.h  (%.1f KB)" %
              (tfl_name, out_dir, n / 1024))
        made += 1
    print("\nDone. Generated %d header(s) under ./%s/" % (made, OUT))
    print("Pair each sv_model.h with the matching sv_constants.h, put both next")
    print("to speaker_verification.ino, and build.")


if __name__ == "__main__":
    main()
