# CLAUDE.md

> **Cleanup 2026-10-28:** `main` now holds only what the paper uses (see README.md).
> Everything else mentioned below — `ecapa_study/`, `deployment/`, `model/prev/`,
> `tinySV_comparison/`, the `ArcFace_Loss_*` notebooks, `data/wav/`, etc. — lives on
> the `misc` branch. The latest `sv_common.py` / `sv_models.py` / `sv_ecapa.py`
> (formerly `ecapa_study/v4/`) are now in `scripts/mfcc_size_study/`. The paper's
> deployment numbers come from `scripts/sv_ondevice/`; Table 5, the compact-mode results
> and the EdgeSV row of Table 2 come from `scripts/table5_rerun/table5_rerun.ipynb`.

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A thesis project ("EdgeSV") on TinyML speaker verification: training small d-vector
embedding models in Python/TensorFlow, comparing them against a TinySV baseline and
an ECAPA-TDNN upper bound, then deploying a quantized model to an Arduino Nicla Voice
(nRF52832) for on-device speaker enrollment/verification. There is no build system,
package manifest, or test suite — this is research code driven from Jupyter notebooks
(mostly run on Google Colab) plus a small Arduino sketch and a Python serial client.
We intend to expand this deployment to Arduino Nano 33 BLE Sense with a mic, so that MFCC and everything else is done on the device.

## Repository layout

- `scripts/comparative_study_refactored/` — the current, de-duplicated experiment
  pipeline. `sv_common.py` (shared config/data/eval/benchmark utilities) and
  `sv_models.py` (the four baseline architectures: 1D CNN, TinySV 2D CNN, each with
  ArcFace or Softmax head) are imported by `sv_driver.ipynb` /
  `sv_inference_timing.ipynb`. See `REFACTOR_GUIDE.md` for the exact notebook setup
  and usage sequence — read it before touching any notebook here.
- `scripts/ecapa_study/` — the ECAPA-TDNN comparison, versioned as `v1`..`v4`
  (`old/` is the earliest attempt). Each version directory is a self-contained copy
  of `sv_common.py` + `sv_models.py`-equivalent (`sv_ecapa.py`) + a driver notebook;
  they are NOT symlinked, so a fix made in `sv_common.py` in one version does not
  propagate to the others. Always check which version's `sv_common.py` a given
  notebook actually imports before editing shared utilities. `v4/sv_pretrained.py`
  evaluates the pretrained VoxCeleb SpeechBrain ECAPA-TDNN as the upper-bound
  reference. `v3/ECAPA_DEVIATIONS.md` is the authoritative log of every
  methodological bug found and fixed while getting ECAPA numbers comparable to
  EdgeSV/TinySV — read it before trusting or citing any ECAPA EER number, and update
  it when you find another deviation.
- `scripts/tinySV_comparison/`, `scripts/tiny_sv_pipeline_exp2.ipynb`,
  `scripts/ArcFace_Loss_tiny_sv_*.ipynb` — earlier/parallel notebook experiments
  (pre-refactor). Treat as historical; prefer the refactored pipeline for new work.
- `scripts/experiment_Colab/sv_simulation.ipynb` — Colab-side simulation of the
  enrollment/verification flow before deploying to hardware. It is old historical stuff.
- `scripts/1D_2D_Dogs_Cats/` — an unrelated sanity-check notebook comparing 1D vs 2D
  CNNs on cats-vs-dogs, used to validate the 1D/2D comparison methodology on a
  non-audio task.
- `scripts/speaker_verification/`, `scripts/ASV/`, `deployment/speaker_verification/`,
  `deployment/Speaker_verification/` — Arduino sketches (`.ino`) plus their paired
  `sv_model.h` (TFLite model as a C byte array) and `sv_constants.h` (MFCC
  normalization stats, model dims, decision threshold) for on-device inference via
  ArduTFLite. `sv_serial.py` is the laptop-side counterpart: records audio, extracts
  MFCCs matching the training pipeline, and streams them to the board over serial.
- `deployment/quantization_results/` — TFLite conversion artifacts: dynamic-range
  INT8 `.tflite` models (`tflite_models/`), their generated `sv_constants_*.h`
  variants (one per architecture/loss combo), `make_sv_model_h.py` (converts a
  `.tflite` file into the `sv_model`/`sv_model_len` C array the sketches expect —
  equivalent to `xxd -i` but with the right symbol names), and
  `after_converter_runs/` (a snapshot of generated Arduino headers, including
  tensor-arena-sizing probe/sweep sketches).
- `model/` — **not** the deployed model despite the name. It holds a 32,296-byte
  full-int8 export claiming 14.00% EER that appears nowhere else in the tree.
  `model/prev/` holds the 32,368-byte full-int8 model (8.64% EER) that every
  deployment folder actually ships. Verify by payload hash, not by folder name.
- `data/wav/` — a handful of manually recorded enrollment/test `.wav` clips used for
  ad-hoc local testing of the serial pipeline.

## Working with the notebooks/scripts

There is no `requirements.txt`; dependencies are installed inline in notebooks via
`%pip install`. Typical stack: `tensorflow`/`keras`, `librosa`, `datasets` (HuggingFace,
for streaming LibriSpeech), `scikit-learn`, `pandas`, `numpy`. The Arduino side needs
the `ArduTFLite` library. The laptop serial client (`sv_serial.py`) needs
`pyserial sounddevice librosa numpy`.

Run it: `python sv_serial.py --port COM3 --mode enroll|verify|interactive` (also
`--constants path/to/sv_constants.h` if not colocated, `--enroll-count N`). The
Arduino sketch's serial protocol is single-byte commands: `E`+MFCC bytes = enroll,
`F` = finalize enrollment (averages + L2-normalizes accumulated embeddings), `V`+MFCC
bytes = verify, `R` = reset, `S` = status, `T` = benchmark inference time on-device.

## Architecture / experiment design

**Front end (shared everywhere):** 13-dim MFCC, 16 kHz, 400-sample FFT (25 ms), 160
hop (10 ms), 40 mel bins, cropped/padded to 80 frames (~0.8 s). An alternative 80-dim
log-mel filterbank / 300-frame front end (`cfg.FEATURE_TYPE = "fbank"`) exists in
`sv_common.py` for the ECAPA ablation but is not the default.

**Data:** LibriSpeech `train-clean-100` (streamed from `openslr/librispeech_asr` via
HuggingFace `datasets`), capped at `MAX_SPEAKERS=200` / `MAX_UTTS_PER_SPEAKER=50`,
cached to disk as pickle keyed by the feature params (`SVConfig.cache_file`).
Evaluation uses LibriSpeech `test-clean` (unseen speakers), also cached (see
`load_test_clean_features`). **Do not change cache-key-relevant `SVConfig` fields
without expecting a full cache rebuild** — caches silently go stale otherwise.

**Models compared (`sv_models.py` in the refactored study):**
- 1D CNN backbone (~20K params) + GlobalAveragePooling1D, embedding dim 64 — the
  EdgeSV architecture, the one actually deployed to the Nicla Voice.
- 2D CNN backbone (~24K params, TinySV Table 2 topology) + Flatten — too large for
  the nRF52832's 64 KB RAM, kept only as a Colab-side comparison baseline.
- ECAPA-TDNN (SE-Res2Net + Attentive Statistics Pooling, `ecapa_study/`), swept over
  channel widths (64/128/256/512 → 0.2M–5.25M params) as a from-scratch upper bound,
  plus the pretrained VoxCeleb SpeechBrain ECAPA as the absolute upper bound.
- Each backbone trains with either a plain Softmax classification head or an ArcFace
  (additive angular margin) head; the trained classifier is then reduced to its
  embedding sub-model (the "d-vector" extractor) for verification.

**Evaluation protocol (`evaluate_full_table4` in `sv_common.py`):** per enrolled
speaker, best-match cosine similarity (`best_match_score` = max cosine vs. n
enrollment embeddings) against balanced genuine/impostor query trials, reporting
Accuracy/F1/EER/AUC for n ∈ {1, 8, 16}. EER/AUC are threshold-free; Accuracy/F1 depend
on `threshold_mode` (`"eer_on_test"` default, or paper-faithful `"global_tau"` fit on
a validation split). `combine_table4` / `run_multiseed` + `combine_multiseed` stack
per-model results into the thesis's comparison tables.

**Model selection pitfall (read before trusting any EER number):** the default
`split_and_normalize` stratifies train/val by speaker label, so val and train share
identities — `val_loss` on that split measures closed-set memorization, not
open-set verification quality. `split_openset()` holds out N speakers entirely and
`openset_eer()` computes an honest open-set EER for checkpoint selection; prefer this
over closed-set `val_loss` for any new model, and see
`ecapa_study/v3/ECAPA_DEVIATIONS.md` for the full history of how much this mistake
(and its variants — holdout-speaker-count parity, BN momentum, LR schedule length,
ArcFace margin warm-up, etc.) skewed early ECAPA numbers.

**Deployment (current target: Arduino Nano 33 BLE Sense / nRF52840).**
`deployment/sv_dep_nano33/` supersedes the Nicla Voice work, which was abandoned
because the Syntiant NDP120 does not expose raw PCM. The step-2 sketch is
standalone: PDM mic → on-device MFCC (CMSIS-DSP, tables generated from librosa) →
TFLM inference → cosine decision, with no laptop in the loop. The `sv_serial.py`
copies still sitting in those folders are step-1 leftovers and are actively
harmful against step-2 firmware.

**Quantization — the constraint that drives everything here.** TFLite Micro runs
float32, float16 and full-integer INT8. It has **no hybrid CONV_2D kernel**, so
dynamic-range ("hybrid") models fail at invoke with `Hybrid models are not
supported on TFLite Micro`. Conv1D layers convert to CONV_2D, so 1D models hit
this too. `sv_common.convert_to_tflite_dynamic()` produces exactly this
unrunnable format, and `deployment/quantization_results/make_sv_model_h.py` only
consumes `*_dynamic.tflite` — so the refactored pipeline cannot, by construction,
emit a flashable model. Full-int8 conversion exists only in the two pre-refactor
`ArcFace_Loss_tiny_sv_*.ipynb` notebooks. Classify any header with
`deployment/sv_dep_nano33/inspect_sv_model_h.py` before flashing.

**Header generation.** `deployment/sv_dep_nano33/make_headers.py` emits
`sv_model.h`, `sv_constants.h` and `sv_mfcc_tables.h` as one matched set, stamped
with a shared `SV_BUILD_ID` (sha256 over model bytes + geometry + mean/std +
threshold). Both sketches `static_assert` that the three ids agree and that the
model's own input shape matches the declared `SV_N_FRAMES`/`SV_N_MFCC`, so a
mismatched set fails at compile time rather than producing meaningless similarity
scores. It reads run metadata the driver notebook already saves
(`mfcc_norm_stats.npz`, `table4_valtau.csv`, `table4_eer.csv`) — never hand-typed.
Headers predating this carry no `SV_BUILD_ID`; the sketches fall back to a
`#warning` plus an `UNSTAMPED HEADERS` line at boot. `make_mfcc_tables.py` is
superseded by it.
